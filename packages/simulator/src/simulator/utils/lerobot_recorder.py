"""LeRobot recorder with extra columns for offline data verification.

This is the repository's base extension of leisaac's ``LeRobotRecorderManager``.
It adds the columns of three verification factors: the object position, the
lighting and the object color; a further factor is appended here.

Every tracked object gets its own dataset column ``object_position.<name>``:
float32 ``(3,)`` = ``[x, y, z]``, position relative to the env origin, metres.
Orientation is not recorded: the tasks randomize only object positions and keep
each object's start rotation fixed (a random rotation can tip an object off the
table, and the reset has to be retried), so the orientation carries no
information about coverage.

The ``object_position.`` prefix is deliberate. LeRobot turns every ``observation.*``
key and every ``action*`` key into a policy input/output
(``lerobot.datasets.utils.dataset_to_policy_features``); any other column is
ignored by policies. These columns are therefore safe for training and rollout,
and are read back by ``packages/data_verification``. New factors use their own
non-``observation.`` prefix, such as ``factor.<name>``, for the same reason.

A factor needs two additions: its feature spec in ``build_with_factors`` below,
and its per-frame value, either from the episode buffer in
``SingleArmFrankaTaskEnvCfg.build_lerobot_frame``
(``tasks/template/single_arm_franka_cfg.py``), like the object positions, or
read from the scene in ``scene_frame`` below, like the lighting
(``lighting.<light>``) and the object colors (``object_color.<name>``,
``scene_factors.py``). The recorder also writes each episode's own task text
(``task_text``), which names the object colors.

Record with ``LeRobotRecorderManager`` from this module, not leisaac's original
class, which writes no verification columns and records env 0 only. This one
records every env (``--num_envs N``): each env has its own episode buffer
(``episode_buffers.py``), and each env's episode is saved when it succeeded.

Keep ``OBJECT_POSITION_KEY_PREFIX`` / ``OBJECT_POSITION_NAMES`` in sync with
``data_verification.dataset``.
"""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

import numpy as np

from .scene_factors import lighting_features, object_color_features

if TYPE_CHECKING:
    from isaaclab.utils.datasets.episode_data import EpisodeData

OBJECT_POSITION_KEY_PREFIX = "object_position."
OBJECT_POSITION_NAMES = ["x", "y", "z"]


def object_position_features(object_names: list[str]) -> dict[str, dict]:
    """LeRobot feature specs for the ``object_position.<name>`` columns."""
    return {
        f"{OBJECT_POSITION_KEY_PREFIX}{name}": {
            "dtype": "float32",
            "shape": (len(OBJECT_POSITION_NAMES),),
            "names": list(OBJECT_POSITION_NAMES),
        }
        for name in object_names
    }


def object_positions_from_episode(episode_data: EpisodeData, dataset_features: dict) -> dict[str, np.ndarray]:
    """Latest object positions from an IsaacLab ``EpisodeData`` buffer.

    Reads the ``states`` entry written by ``PostStepStatesRecorder`` (part of
    ``ActionStateRecorderManagerCfg``), which stores env-relative root poses
    ``[x, y, z, qw, qx, qy, qz]``; only the position is kept. Only columns declared in ``dataset_features`` are returned.
    """
    rigid_states = episode_data._data.get("states", {}).get("rigid_object", {})
    frame = {}
    for key in dataset_features:
        if not key.startswith(OBJECT_POSITION_KEY_PREFIX):
            continue
        name = key[len(OBJECT_POSITION_KEY_PREFIX) :]
        frame[key] = rigid_states[name]["root_pose"][-1][:3].cpu().numpy().astype(np.float32)
    return frame


def scene_frame(env, light_names: list[str], color_names: list[str], env_id: int = 0) -> dict[str, np.ndarray]:
    """``lighting.<name>`` and ``object_color.<name>`` values of ``env_id``, read from the scene now."""
    from .scene_factors import LIGHTING_KEY_PREFIX, OBJECT_COLOR_KEY_PREFIX, light_values, object_colors

    frame = {}
    for name in light_names:
        frame[f"{LIGHTING_KEY_PREFIX}{name}"] = np.asarray(light_values(env.scene, name, [env_id])[0], dtype=np.float32)
    for name, values in object_colors(env.scene, color_names, [env_id]).items():
        frame[f"{OBJECT_COLOR_KEY_PREFIX}{name}"] = np.asarray(values[0], dtype=np.float32)
    return frame


@cache
def _make_recorder_manager_class():
    import leisaac.enhance.managers.lerobot_recorder_manager as leisaac_recorder
    import torch
    from isaaclab.managers import RecorderManager
    from isaaclab.utils.datasets.episode_data import EpisodeData

    from .episode_buffers import EpisodeBuffers

    class LeRobotRecorderManager(leisaac_recorder.LeRobotRecorderManager):
        """leisaac's LeRobot recorder plus the verification columns, recording every env.

        leisaac builds the dataset features inside ``__init__`` with no
        extension hook, so the feature builder is wrapped for the duration of
        the base constructor only. Tracked objects come from
        ``env.cfg.tracked_object_names``, which must not be empty.

        leisaac records env 0 only and, with ``num_envs > 1``, saves env 0's
        frames once per finished env. Here every env has its own episode
        buffer (``EpisodeBuffers``): each env's frames go to its own buffer,
        and at reset each env's episode is saved when it succeeded and dropped
        otherwise, so N envs record N episodes per round.
        """

        def __init__(self, cfg, dataset_cfg, env):
            object_names = list(getattr(env.cfg, "tracked_object_names", []))
            if not object_names:
                raise ValueError(
                    f"{type(env.cfg).__name__}.tracked_object_names is empty: no object positions would be recorded "
                    "and the dataset could not be verified. List the task's rigid objects there."
                )
            self._object_names = object_names
            self._light_names = list(getattr(env.cfg, "recorded_light_names", []))
            self._color_names = list(getattr(env.cfg, "object_references", {}))
            base_build = leisaac_recorder.build_feature_from_env
            light_names, color_names = self._light_names, self._color_names

            def build_with_factors(env, dataset_cfg):
                features = base_build(env, dataset_cfg)
                features.update(object_position_features(object_names))
                features.update(lighting_features(light_names))
                features.update(object_color_features(color_names))
                # Append the feature specs of further verification factors here.
                return features

            leisaac_recorder.build_feature_from_env = build_with_factors
            try:
                super().__init__(cfg, dataset_cfg, env)
            finally:
                leisaac_recorder.build_feature_from_env = base_build

            dataset = self._dataset_file_handler._lerobot_dataset
            fast_encode = bool(getattr(dataset_cfg, "fast_encode", True))
            vcodec_gop = getattr(dataset_cfg, "vcodec_gop", None)
            encode_workers = int(getattr(dataset_cfg, "encode_workers", 2) or 2)

            # Configure video codec: auto-selects hardware encoder (e.g. h264_nvenc) for new
            # or H.264-resumed datasets while keeping codec consistent when resuming AV1 datasets.
            requested_vcodec = getattr(dataset_cfg, "vcodec", None)
            if requested_vcodec and requested_vcodec != "auto":
                from lerobot.datasets.video_utils import resolve_vcodec

                dataset.vcodec = resolve_vcodec(requested_vcodec)
            elif requested_vcodec == "auto":
                from lerobot.datasets.video_utils import detect_available_hw_encoders, resolve_vcodec

                existing_codec = None
                for key in getattr(dataset.meta, "video_keys", ()):
                    info = dataset.meta.features.get(key, {}).get("info") or {}
                    if info.get("video.codec"):
                        existing_codec = info["video.codec"]
                        break
                if existing_codec is None:
                    dataset.vcodec = resolve_vcodec("auto")
                elif existing_codec == "h264":
                    hw = detect_available_hw_encoders()
                    dataset.vcodec = "h264_nvenc" if "h264_nvenc" in hw else resolve_vcodec("h264")

            # Async PNG writer is only needed when not using direct RAM-to-video encoding.
            if not fast_encode:
                writer_threads = int(getattr(dataset_cfg, "image_writer_threads", 0) or 0)
                if writer_threads > 0 and getattr(dataset, "image_writer", None) is None:
                    dataset.start_image_writer(num_processes=0, num_threads=writer_threads)

            self._buffers = EpisodeBuffers(
                dataset,
                ram_video_buffer=fast_encode,
                async_save=fast_encode,
                max_queued_saves=max(8, env.num_envs * 2),
                vcodec_gop=vcodec_gop,
                encode_workers=encode_workers,
            )
            # leisaac's handler raises NotImplementedError here; include queued async saves so
            # --target_episodes stops accurately without overshooting.
            self._dataset_file_handler.get_num_episodes = (
                lambda: dataset.meta.total_episodes + self._buffers.pending_saves
            )
            self._cached_scene_frame: dict[int, dict] = {}
            self._cached_task_text: dict[int, str] = {}
            self._camera_feature_keys: list[tuple[str, str]] = [
                (k, k.split(".")[-1])
                for k in self._dataset_cfg.features.keys()
                if k.startswith("observation.images.")
            ]
            # Enable batched GPU->CPU fast path (eliminating ~96 per-env syncs/step and
            # deduplicating 30 Hz camera frames inside 60 Hz episodes) when all dataset
            # features are covered by standard policy/scene tensors.
            _auto_keys = {"index", "episode_index", "frame_index", "timestamp", "task_index"}
            _known_prefixes = ("observation.images.", OBJECT_POSITION_KEY_PREFIX, "lighting.", "object_color.")
            _known_keys = {"action", "observation.state", *_auto_keys}
            _all_supported = all(
                key in _known_keys or key.startswith(_known_prefixes)
                for key in self._dataset_cfg.features
            )
            self._batched_fast_record = bool(
                fast_encode
                and _all_supported
                and hasattr(env, "action_manager")
                and hasattr(env, "obs_buf")
            )
            self._pending_action: np.ndarray | None = None
            self._pending_state: np.ndarray | None = None
            self._last_cam_ts: dict[str, torch.Tensor] = {}
            self._last_cam_cpu: dict[str, np.ndarray] = {}
            for env_id in range(env.num_envs):
                self._episodes.setdefault(env_id, EpisodeData())

        def reset(self, env_ids=None) -> dict:
            if env_ids is None:
                self._cached_scene_frame.clear()
                self._cached_task_text.clear()
            else:
                ids = env_ids.tolist() if isinstance(env_ids, torch.Tensor) else list(env_ids)
                for env_id in ids:
                    self._cached_scene_frame.pop(int(env_id), None)
                    self._cached_task_text.pop(int(env_id), None)
            self._last_cam_ts.clear()
            self._last_cam_cpu.clear()
            self._pending_action = None
            self._pending_state = None
            return super().reset(env_ids)

        def record_pre_step(self) -> None:
            if not self._batched_fast_record:
                super().record_pre_step()
                return
            env = self._env
            if not bool((self._env_steps_record + 1 > self._skip_frames).any().item()):
                return
            policy_obs = env.obs_buf.get("policy")
            if not isinstance(policy_obs, dict) or "joint_pos" not in policy_obs:
                self._batched_fast_record = False
                super().record_pre_step()
                return
            self._pending_action = env.action_manager.action.detach().cpu().numpy()
            self._pending_state = policy_obs["joint_pos"].detach().cpu().numpy()
            for _, cam_key in self._camera_feature_keys:
                sensor = None
                try:
                    sensor = env.scene[cam_key]
                except KeyError:
                    pass
                ts = getattr(sensor, "_timestamp_last_update", None)
                if (
                    ts is not None
                    and cam_key in self._last_cam_ts
                    and cam_key in self._last_cam_cpu
                    and not bool((ts != self._last_cam_ts[cam_key]).any().item())
                ):
                    # Camera did not render a new frame (e.g. 30 Hz camera in 60 Hz sim):
                    # reuse host buffer reference (0 PCIe transfer, 0 extra RAM).
                    continue
                img_t = policy_obs[cam_key]
                if img_t.dtype != torch.uint8:
                    img_t = (img_t * 255.0).clamp(0, 255).to(torch.uint8) if img_t.is_floating_point() else img_t.to(torch.uint8)
                arr = np.ascontiguousarray(img_t.detach().cpu().numpy())
                self._last_cam_cpu[cam_key] = arr
                if ts is not None:
                    self._last_cam_ts[cam_key] = ts.clone()

        def record_post_step(self) -> None:
            """Add one frame per env to that env's episode buffer (after the first ``_skip_frames`` steps)."""
            env = self._env
            if self._batched_fast_record and self._pending_action is not None and self._pending_state is not None:
                self._env_steps_record += 1
                if not bool((self._env_steps_record > self._skip_frames).any().item()):
                    return
                origins = env.scene.env_origins
                obj_pos_batches = {
                    f"{OBJECT_POSITION_KEY_PREFIX}{name}": (
                        env.scene[name].data.root_pos_w - origins
                    ).to(dtype=torch.float32).cpu().numpy()
                    for name in self._object_names
                }
                has_task_text = hasattr(env.cfg, "task_text")
                default_task = env.cfg.task_description
                for env_id in range(env.num_envs):
                    if self._env_steps_record[env_id] <= self._skip_frames:
                        continue
                    if env_id not in self._cached_scene_frame:
                        self._cached_scene_frame[env_id] = scene_frame(env, self._light_names, self._color_names, env_id)
                    if has_task_text:
                        if env_id not in self._cached_task_text:
                            self._cached_task_text[env_id] = env.cfg.task_text(env, env_id)
                        task_str = self._cached_task_text[env_id]
                    else:
                        task_str = default_task
                    frame = {
                        "action": self._pending_action[env_id],
                        "observation.state": self._pending_state[env_id],
                        "task": task_str,
                    }
                    for frame_key, cam_key in self._camera_feature_keys:
                        frame[frame_key] = self._last_cam_cpu[cam_key][env_id]
                    for obj_key, batch in obj_pos_batches.items():
                        frame[obj_key] = batch[env_id]
                    frame.update(self._cached_scene_frame[env_id])
                    self._buffers.add_frame(env_id, frame)
                self._pending_action = None
                self._pending_state = None
                return

            RecorderManager.record_post_step(self)
            for env_id in range(env.num_envs):
                self._env_steps_record[env_id] += 1
                if self._env_steps_record[env_id] <= self._skip_frames:
                    continue
                frame = env.cfg.build_lerobot_frame(self._episodes[env_id], self._dataset_cfg)
                # Lighting, object colors, and task text are randomized at reset and constant within an episode.
                if env_id not in self._cached_scene_frame:
                    self._cached_scene_frame[env_id] = scene_frame(env, self._light_names, self._color_names, env_id)
                frame.update(self._cached_scene_frame[env_id])
                if hasattr(env.cfg, "task_text"):
                    if env_id not in self._cached_task_text:
                        self._cached_task_text[env_id] = env.cfg.task_text(env, env_id)
                    frame["task"] = self._cached_task_text[env_id]
                self._buffers.add_frame(env_id, frame)
                self._episodes[env_id]._data.clear()

        def export_episodes(self, env_ids=None) -> None:
            """Save each given env's episode if it succeeded, drop it otherwise."""
            if len(self.active_terms) == 0:
                return
            if env_ids is None:
                env_ids = list(range(self._env.num_envs))
            if isinstance(env_ids, torch.Tensor):
                env_ids = env_ids.tolist()
            for env_id in env_ids:
                if env_id in self._episodes:
                    if self._episodes[env_id].success and self._buffers.save(env_id):
                        self._exported_successful_episode_count[env_id] = (
                            self._exported_successful_episode_count.get(env_id, 0) + 1
                        )
                    else:
                        self._buffers.discard(env_id)
                        self._exported_failed_episode_count[env_id] = (
                            self._exported_failed_episode_count.get(env_id, -1) + 1
                        )  # default -1: the first reset has no episode
                self._episodes[env_id] = EpisodeData()
                self._cached_scene_frame.pop(int(env_id), None)
                self._cached_task_text.pop(int(env_id), None)

        def finalize(self):
            self._buffers.discard_all()  # episodes that never reached a reset
            self._buffers.close()  # wait for background async episode saves to finish
            dataset = self._dataset_file_handler._lerobot_dataset
            if getattr(dataset, "image_writer", None) is not None:
                dataset.stop_image_writer()
            super().finalize()

    return LeRobotRecorderManager


def __getattr__(name: str):
    # Lazy so this module stays importable without leisaac/IsaacLab.
    if name == "LeRobotRecorderManager":
        return _make_recorder_manager_class()
    raise AttributeError(name)
