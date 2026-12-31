"""SAM 3.1 process boundary. No model imports or CUDA work in the controller."""

from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import subprocess
import sys

import numpy as np


def segment(predictor, rgb, prompts, threshold):
    """One in-memory image session per event, with independent text queries."""
    from PIL import Image

    request = predictor.handle_request
    # The predictor resizes to a square. Avoid stretching a wide table crop.
    h, w = rgb.shape[:2]
    side = max(h, w)
    y, x = (side - h) // 2, (side - w) // 2
    canvas = Image.new("RGB", (side, side), (128, 128, 128))
    canvas.paste(Image.fromarray(rgb), (x, y))
    sid = request(dict(type="start_session", resource_path=[canvas]))["session_id"]
    try:
        matches = []
        for subtype, text in prompts:
            response = request(
                dict(
                    type="add_prompt", session_id=sid, frame_index=0, text=text, output_prob_thresh=threshold
                )
            )
            out = response["outputs"]
            scores = np.asarray(out["out_probs"])
            masks = np.asarray(out["out_binary_masks"])
            if (
                scores.ndim != 1
                or masks.shape != (len(scores), side, side)
                or masks.dtype != np.bool_
                or not np.isfinite(scores).all()
            ):
                raise ValueError("Malformed SAM 3.1 output")
            for score, mask in zip(scores, masks[:, y : y + h, x : x + w]):
                if threshold <= score <= 1 and mask.any():
                    matches.append((subtype, float(score), np.packbits(mask)))
        return matches
    finally:
        request(dict(type="close_session", session_id=sid, run_gc_collect=False))


def serve(stream, predictor):
    stream.write(b"ready\n")
    stream.flush()
    while line := stream.readline():
        height, width, prompts, threshold = json.loads(line)
        pixels = stream.read(height * width * 3)
        rgb = np.frombuffer(pixels, dtype=np.uint8).reshape(height, width, 3)
        masks = segment(predictor, rgb, prompts, threshold)
        stream.write(json.dumps([(k, p) for k, p, _ in masks]).encode() + b"\n")
        for _, _, packed in masks:
            stream.write(packed)
        stream.flush()


class Sam31Process:
    """Persistent private Linux socket. Only the background thread calls infer."""

    def __init__(self, python, checkpoint):
        path = Path(checkpoint).expanduser()
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Local SAM 3.1 checkpoint required: {path}")
        env = os.environ.copy()
        for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
            env.pop(key, None)
        env.update(HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        self.sock, child = socket.socketpair()
        try:
            with child:
                self.proc = subprocess.Popen(
                    [
                        str(python),
                        "-I",
                        str(Path(__file__).resolve()),
                        str(child.fileno()),
                        str(path.absolute()),
                    ],
                    pass_fds=(child.fileno(),),
                    env=env,
                    stdin=subprocess.DEVNULL,
                )
            self.sock.settimeout(180)
            self.stream = self.sock.makefile("rwb")
            if self.stream.readline() != b"ready\n":
                raise RuntimeError("SAM 3.1 failed to start. See worker stderr.")
            self.sock.settimeout(15)
        except BaseException:
            self.close()
            raise

    def infer(self, rgb, prompts, threshold):
        h, w = rgb.shape[:2]
        self.stream.write(json.dumps((h, w, prompts, threshold)).encode() + b"\n")
        self.stream.write(memoryview(rgb).cast("B"))
        self.stream.flush()
        header = self.stream.readline()
        if not header:
            raise ConnectionError("SAM 3.1 worker stopped")
        found = []
        for kind, score in json.loads(header):
            buf = self.stream.read((h * w + 7) // 8)
            if len(buf) != (h * w + 7) // 8:
                raise EOFError("Truncated SAM 3.1 mask")
            mask = np.unpackbits(np.frombuffer(buf, dtype=np.uint8), count=h * w).view(bool).reshape(h, w)
            found.append((kind, score, mask))
        return found

    def close(self):
        try:
            if hasattr(self, "stream"):
                self.stream.close()
        finally:
            self.sock.close()
            if hasattr(self, "proc"):
                try:
                    self.proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.proc.terminate()
                    try:
                        self.proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        self.proc.kill()
                        self.proc.wait()


if __name__ == "__main__":
    from sam3.model_builder import build_sam3_predictor

    with socket.socket(fileno=int(sys.argv[1])) as sock, sock.makefile("rwb") as stream:
        model = build_sam3_predictor(
            version="sam3.1",
            checkpoint_path=sys.argv[2],
            use_fa3=False,
            async_loading_frames=False,
            compile=False,
        )
        serve(stream, model)
