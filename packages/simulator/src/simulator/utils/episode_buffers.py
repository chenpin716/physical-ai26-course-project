"""One LeRobot episode buffer per parallel environment.

``LeRobotDataset`` holds a single ``episode_buffer``, and its camera frames
are written to ``images/<camera>/episode-<index>/`` as they arrive, where
``<index>`` is the episode's final index. With several environments recording
at once, every environment needs its own buffer and its own image directory,
and only the episodes that succeed may take the next index.

``EpisodeBuffers`` keeps one buffer per environment under a temporary episode
index (``TEMP_EPISODE_INDEX + env_id``). ``save(env_id)`` gives the episode the
dataset's next index, moves its images there, and saves it; ``discard(env_id)``
drops it with its images. Environments therefore finish and save in any
order, and a failed episode in one environment leaves the others untouched.

When ``ram_video_buffer=True``, video frames are kept in RAM as uint8 arrays
instead of being PNG-compressed to disk on every step, and encoded directly
from memory via PyAV (supporting hardware encoders like ``h264_nvenc``).
When ``async_save=True``, completed episodes are encoded and written on a
background coordinator thread so GPU simulation overlaps with video encoding.

Only needs ``lerobot``; IsaacLab is not imported, so this is testable on the host.
"""

from __future__ import annotations

import concurrent.futures
import logging
import queue
import shutil
import tempfile
import threading
from pathlib import Path

import numpy as np

TEMP_EPISODE_INDEX = 1_000_000
"""Episode index of environment 0's unsaved buffer; environment ``i`` uses this + ``i``."""

_AV_OPEN_LOCK = threading.Lock()
_AV_LOG_CONFIGURED = False


def _to_uint8_hwc(img) -> np.ndarray:
    """Convert an image tensor/ndarray to contiguous uint8 HWC for PyAV."""
    if hasattr(img, "detach"):
        img = img.detach().cpu().numpy()
    arr = np.asarray(img)
    if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0 if np.issubdtype(arr.dtype, np.floating) else arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def _encode_ram_video(
    frames: list[np.ndarray],
    video_key: str,
    episode_index: int,
    root: Path,
    fps: int,
    vcodec: str,
    encoder_threads: int | None = None,
    gop: int | None = None,
) -> Path:
    """Encode in-memory uint8 HWC RGB frames directly to a temporary MP4 via PyAV."""
    import av
    from lerobot.datasets.video_utils import _get_codec_options, resolve_vcodec

    resolved_codec = resolve_vcodec(vcodec)
    height, width = frames[0].shape[:2]
    if resolved_codec in ("h264_nvenc", "hevc_nvenc") and (width < 160 or height < 64):
        resolved_codec = "h264" if resolved_codec == "h264_nvenc" else "hevc"
    temp_path = Path(tempfile.mkdtemp(dir=root)) / f"{video_key}_{episode_index:03d}.mp4"

    effective_gop = 15 if (gop is None and resolved_codec in ("h264_nvenc", "hevc_nvenc")) else (gop if gop is not None else 2)
    video_options = _get_codec_options(resolved_codec, g=effective_gop, crf=30, preset=None)
    if resolved_codec in ("h264_nvenc", "hevc_nvenc"):
        # Moderate GOP (default 15 = 0.25s at 60 fps) with no B-frames keeps torchcodec random
        # seeking fast while cutting MP4 size ~3-4x vs g=2.
        video_options["g"] = str(effective_gop)
        video_options["bf"] = "0"
    if encoder_threads is not None:
        if resolved_codec == "libsvtav1":
            lp_param = f"lp={encoder_threads}"
            if "svtav1-params" in video_options:
                video_options["svtav1-params"] += f":{lp_param}"
            else:
                video_options["svtav1-params"] = lp_param
        elif resolved_codec not in ("h264_nvenc", "hevc_nvenc"):
            video_options["threads"] = str(encoder_threads)

    global _AV_LOG_CONFIGURED
    if not _AV_LOG_CONFIGURED:
        with _AV_OPEN_LOCK:
            if not _AV_LOG_CONFIGURED:
                logging.getLogger("libav").setLevel(av.logging.WARNING)
                av.logging.set_level(av.logging.WARNING)
                _AV_LOG_CONFIGURED = True

    is_nvenc = resolved_codec in ("h264_nvenc", "hevc_nvenc")

    def _run_encode() -> None:
        with av.open(str(temp_path), "w") as container:
            stream = container.add_stream(resolved_codec, fps, options=video_options)
            stream.pix_fmt = "yuv420p"
            stream.width = width
            stream.height = height
            for frame_rgb in frames:
                av_frame = av.VideoFrame.from_ndarray(frame_rgb, format="rgb24")
                for packet in stream.encode(av_frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)

    if is_nvenc:
        # FFmpeg's libnvidia-encode / CUDA context teardown is not thread-safe across
        # concurrent NVENC sessions in the same process; serialize NVENC calls (>2000 fps
        # on RTX 3090) while keeping CPU stats, parquet, and MP4 mux/commit overlapped.
        with _AV_OPEN_LOCK:
            _run_encode()
    else:
        _run_encode()
    if not temp_path.exists():
        raise OSError(f"Video encoding did not produce output file: {temp_path}")
    return temp_path


def _compute_ram_video_stats(frames: list[np.ndarray]) -> dict:
    """Compute LeRobot-compatible normalized per-channel stats directly from RAM uint8 HWC frames."""
    from lerobot.datasets.compute_stats import (
        DEFAULT_QUANTILES,
        auto_downsample_height_width,
        get_feature_stats,
        sample_indices,
    )

    indices = sample_indices(len(frames))
    sampled = None
    for i, idx in enumerate(indices):
        chw = np.transpose(frames[idx], (2, 0, 1))
        img = auto_downsample_height_width(chw)
        if sampled is None:
            sampled = np.empty((len(indices), *img.shape), dtype=np.uint8)
        sampled[i] = img
    stats = get_feature_stats(sampled, axis=(0, 2, 3), keepdims=True, quantile_list=DEFAULT_QUANTILES)
    return {k: v if k == "count" else np.squeeze(v / 255.0, axis=0) for k, v in stats.items()}


class EpisodeBuffers:
    def __init__(
        self,
        dataset,
        *,
        ram_video_buffer: bool = False,
        async_save: bool = False,
        max_queued_saves: int = 24,
        vcodec_gop: int | None = None,
        encode_workers: int = 2,
    ) -> None:
        if getattr(dataset, "_streaming_encoder", None) is not None:
            raise ValueError("EpisodeBuffers needs a LeRobotDataset without streaming encoding (one encoder per dataset)")
        self.dataset = dataset
        self._buffers: dict[int, dict] = {}
        self._ram_frames: dict[int, dict[str, list[np.ndarray]]] = {}
        self._video_keys = tuple(key for key, ft in dataset.features.items() if ft["dtype"] == "video")
        self._ram_video_buffer = bool(ram_video_buffer and self._video_keys)
        self._async_save = bool(async_save and self._ram_video_buffer)
        self._vcodec_gop = vcodec_gop
        self._encode_workers = max(1, int(encode_workers))
        self._temp_encode_seq = 0

        self._save_queue: queue.Queue | None = None
        self._save_thread: threading.Thread | None = None
        self._encode_pool: concurrent.futures.ThreadPoolExecutor | None = None
        self._save_error: BaseException | None = None
        self._pending_lock = threading.Lock()
        self._pending_saves = 0

        if self._async_save:
            self._save_queue = queue.Queue(maxsize=max(1, max_queued_saves))
            if self._encode_workers > 1:
                self._encode_pool = concurrent.futures.ThreadPoolExecutor(
                    max_workers=self._encode_workers, thread_name_prefix="lerobot-nvenc"
                )
            self._save_thread = threading.Thread(target=self._save_worker_loop, name="lerobot-async-save", daemon=True)
            self._save_thread.start()

    @property
    def pending_saves(self) -> int:
        with self._pending_lock:
            return self._pending_saves

    def _raise_if_save_error(self) -> None:
        if self._save_error is not None:
            err = self._save_error
            self._save_error = None
            raise RuntimeError("Background episode save failed") from err

    def _camera_keys(self) -> list[str]:
        return [key for key, ft in self.dataset.features.items() if ft["dtype"] in ("image", "video")]

    def _image_dir(self, episode_index: int, key: str) -> Path:
        return self.dataset._get_image_file_path(episode_index, key, frame_index=0).parent

    def _remove_images(self, episode_index: int) -> None:
        for key in self._camera_keys():
            shutil.rmtree(self._image_dir(episode_index, key), ignore_errors=True)

    def frames(self, env_id: int) -> int:
        buffer = self._buffers.get(env_id)
        return 0 if buffer is None else buffer["size"]

    def add_frame(self, env_id: int, frame: dict) -> None:
        self._raise_if_save_error()
        if self._ram_video_buffer:
            self._add_frame_ram(env_id, frame)
            return
        if env_id not in self._buffers:
            temp = TEMP_EPISODE_INDEX + env_id
            # Frames of an earlier unsaved episode (e.g. after a crash) must not end up in this one.
            self._remove_images(temp)
            self._buffers[env_id] = self.dataset.create_episode_buffer(episode_index=temp)
        dataset = self.dataset
        dataset.episode_buffer = self._buffers[env_id]
        try:
            dataset.add_frame(frame)
        finally:
            self._buffers[env_id] = dataset.episode_buffer
            dataset.episode_buffer = None

    def _add_frame_ram(self, env_id: int, frame: dict) -> None:
        """Append one frame keeping video tensors in RAM (zero PNG I/O)."""
        dataset = self.dataset
        if env_id not in self._buffers:
            temp = TEMP_EPISODE_INDEX + env_id
            self._buffers[env_id] = dataset.create_episode_buffer(episode_index=temp)
            self._ram_frames[env_id] = {key: [] for key in self._video_keys}

        buf = self._buffers[env_id]
        ram = self._ram_frames[env_id]
        frame_index = buf["size"]
        timestamp = frame["timestamp"] if "timestamp" in frame else frame_index / dataset.fps
        buf["frame_index"].append(frame_index)
        buf["timestamp"].append(timestamp)
        buf["task"].append(frame["task"])

        for key, value in frame.items():
            if key in ("timestamp", "task"):
                continue
            if key not in dataset.features:
                raise ValueError(f"An element of the frame is not in the features. '{key}' not in '{dataset.features.keys()}'.")
            dtype = dataset.features[key]["dtype"]
            if dtype == "video":
                ram[key].append(_to_uint8_hwc(value))
                buf[key].append(None)
            elif dtype == "image":
                arr = _to_uint8_hwc(value)
                img_path = dataset._get_image_file_path(
                    episode_index=buf["episode_index"], image_key=key, frame_index=frame_index
                )
                if frame_index == 0:
                    img_path.parent.mkdir(parents=True, exist_ok=True)
                dataset._save_image(arr, img_path, 6)
                buf[key].append(str(img_path))
            else:
                if hasattr(value, "detach"):
                    value = value.detach().cpu().numpy()
                buf[key].append(value)

        buf["size"] += 1

    def _preencode_ram_episode(
        self, ram_frames: dict[str, list[np.ndarray]], temp_seq: int
    ) -> tuple[dict[str, dict], dict[str, Path]]:
        """Compute video stats, encode all cameras to temp MP4s, and release RAM frames."""
        dataset = self.dataset
        video_keys = list(self._video_keys)
        video_stats = {vk: _compute_ram_video_stats(ram_frames[vk]) for vk in video_keys}
        temp_paths: dict[str, Path] = {}
        try:
            if len(video_keys) > 1:
                with concurrent.futures.ThreadPoolExecutor(max_workers=len(video_keys)) as executor:
                    futs = {
                        executor.submit(
                            _encode_ram_video,
                            ram_frames[vk],
                            vk,
                            temp_seq,
                            dataset.root,
                            dataset.fps,
                            dataset.vcodec,
                            getattr(dataset, "_encoder_threads", None),
                            self._vcodec_gop,
                        ): vk
                        for vk in video_keys
                    }
                    for fut in concurrent.futures.as_completed(futs):
                        vk = futs[fut]
                        temp_paths[vk] = fut.result()
            else:
                vk = video_keys[0]
                temp_paths[vk] = _encode_ram_video(
                    ram_frames[vk],
                    vk,
                    temp_seq,
                    dataset.root,
                    dataset.fps,
                    dataset.vcodec,
                    getattr(dataset, "_encoder_threads", None),
                    self._vcodec_gop,
                )
        finally:
            # Release RAM buffers immediately after encoding (even on failure).
            ram_frames.clear()
        return video_stats, temp_paths

    def _commit_encoded_episode(
        self,
        buffer: dict,
        video_stats: dict[str, dict],
        temp_paths: dict[str, Path],
    ) -> None:
        """Persist pre-encoded episode parquet + video + metadata serially to LeRobotDataset."""
        from lerobot.datasets.compute_stats import compute_episode_stats

        dataset = self.dataset
        episode_index = dataset.meta.total_episodes
        episode_length = buffer.pop("size")
        tasks = buffer.pop("task")
        episode_tasks = list(set(tasks))

        buffer["index"] = np.arange(dataset.meta.total_frames, dataset.meta.total_frames + episode_length)
        buffer["episode_index"] = np.full((episode_length,), episode_index)
        dataset.meta.save_episode_tasks(episode_tasks)
        buffer["task_index"] = np.array([dataset.meta.get_task_index(task) for task in tasks])

        non_video_features = {k: v for k, v in dataset.features.items() if v["dtype"] != "video"}
        non_video_buffer = {}
        for key, ft in dataset.features.items():
            if key in ("index", "episode_index", "task_index"):
                non_video_buffer[key] = buffer[key]
                continue
            if ft["dtype"] == "video":
                continue
            if ft["dtype"] in ("image", "string"):
                non_video_buffer[key] = buffer[key]
            else:
                buffer[key] = np.stack(buffer[key])
                non_video_buffer[key] = buffer[key]

        if dataset.image_writer is not None:
            dataset._wait_image_writer()

        ep_stats = compute_episode_stats(non_video_buffer, non_video_features)
        ep_stats.update(video_stats)

        ep_metadata = dataset._save_episode_data(buffer)
        for vk in self._video_keys:
            ep_metadata.update(dataset._save_episode_video(vk, episode_index, temp_path=temp_paths[vk]))

        dataset.meta.save_episode(episode_index, episode_length, episode_tasks, ep_stats, ep_metadata)

    def _commit_ram_episode(self, buffer: dict, ram_frames: dict[str, list[np.ndarray]]) -> None:
        """Encode in-memory video frames and persist parquet + video + metadata to LeRobotDataset."""
        self._temp_encode_seq += 1
        video_stats, temp_paths = self._preencode_ram_episode(ram_frames, self._temp_encode_seq)
        self._commit_encoded_episode(buffer, video_stats, temp_paths)

    def _save_worker_loop(self) -> None:
        assert self._save_queue is not None
        while True:
            item = self._save_queue.get()
            if item is None:
                self._save_queue.task_done()
                break
            buffer, encode_future, ram_frames = item
            try:
                if encode_future is not None:
                    video_stats, temp_paths = encode_future.result()
                    self._commit_encoded_episode(buffer, video_stats, temp_paths)
                else:
                    assert ram_frames is not None
                    self._commit_ram_episode(buffer, ram_frames)
            except BaseException as exc:
                self._save_error = exc
                if ram_frames is not None:
                    ram_frames.clear()
            finally:
                with self._pending_lock:
                    self._pending_saves -= 1
                self._save_queue.task_done()

    def save(self, env_id: int) -> bool:
        """Save ``env_id``'s episode as the dataset's next episode; False if it has no frame."""
        self._raise_if_save_error()
        buffer = self._buffers.pop(env_id, None)
        ram_frames = self._ram_frames.pop(env_id, None)
        if buffer is None or buffer["size"] == 0:
            return False

        if self._ram_video_buffer:
            assert ram_frames is not None
            if self._async_save and self._save_queue is not None:
                with self._pending_lock:
                    self._pending_saves += 1
                if self._encode_pool is not None:
                    self._temp_encode_seq += 1
                    fut = self._encode_pool.submit(self._preencode_ram_episode, ram_frames, self._temp_encode_seq)
                    self._save_queue.put((buffer, fut, None))
                else:
                    self._save_queue.put((buffer, None, ram_frames))
            else:
                self._commit_ram_episode(buffer, ram_frames)
            return True

        dataset = self.dataset
        temp, index = buffer["episode_index"], dataset.meta.total_episodes
        if dataset.image_writer is not None:
            dataset._wait_image_writer()
        for key in self._camera_keys():
            source, target = self._image_dir(temp, key), self._image_dir(index, key)
            shutil.rmtree(target, ignore_errors=True)
            target.parent.mkdir(parents=True, exist_ok=True)
            source.rename(target)
            buffer[key] = [str(target / Path(p).name) for p in buffer[key]]
        buffer["episode_index"] = index
        dataset.episode_buffer = buffer
        # Use ThreadPoolExecutor for multi-camera encoding: avoids multiprocessing 'spawn'
        # re-importing Isaac Sim's top-level AppLauncher while PyAV/PIL release the GIL.
        orig_executor = concurrent.futures.ProcessPoolExecutor
        concurrent.futures.ProcessPoolExecutor = concurrent.futures.ThreadPoolExecutor
        try:
            dataset.save_episode(parallel_encoding=True)
        finally:
            concurrent.futures.ProcessPoolExecutor = orig_executor
        return True

    def flush(self) -> None:
        """Wait for all queued background episode saves to complete."""
        if self._save_queue is not None:
            self._save_queue.join()
        self._raise_if_save_error()

    def close(self) -> None:
        """Flush and shut down the background save worker."""
        self.flush()
        if self._save_queue is not None and self._save_thread is not None:
            self._save_queue.put(None)
            self._save_thread.join(timeout=30)
            self._save_thread = None
        if self._encode_pool is not None:
            self._encode_pool.shutdown(wait=True)
            self._encode_pool = None

    def discard(self, env_id: int) -> None:
        buffer = self._buffers.pop(env_id, None)
        self._ram_frames.pop(env_id, None)
        if buffer is not None and not self._ram_video_buffer:
            if self.dataset.image_writer is not None:
                self.dataset._wait_image_writer()
            self._remove_images(buffer["episode_index"])

    def discard_all(self) -> None:
        for env_id in list(self._buffers):
            self.discard(env_id)
