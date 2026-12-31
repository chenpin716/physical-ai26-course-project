"""Closed-loop evaluator for Route A (`adv45` 45-deg + Dual-View Front/Wrist Pure-RGB Dynamic Mask
+ Full-Param Native 8D Joint-Space Pi0.5 + Policy Withdrawal + ADR-2 Open-Gripper Recovery).

Strict Pure-RGB & Official Scoring Contract:
  - Uses exact official `sim91.py` (`single16`) / `sim143.py` (`multi20`) simulators & terminal scoring.
  - Zero simulator ground-truth poses enter perception, planning, masks, or control.
  - Front RGB mask: exact causal `AlignedPrompt` + `support69.Support` (100% train/eval parity).
  - Wrist RGB mask: exact shared `color16.adv45_dual_mask.DualMaskTracker` (100% train/eval parity).
  - Action space: native 8D joint positions (zero damped TCP IK singularities), enforcing `LIMITS`,
    PD target lead clamping, and `clear_physics` table/self-collision safety.
  - Recovery: ADR-2 after failed picks. HOME after placement only for a stalled scan view.
"""

from __future__ import annotations

import argparse
from contextlib import closing, contextmanager
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import os
from itertools import chain
from pathlib import Path
import socket
import subprocess
import sys
from time import perf_counter

import cv2
import numpy as np
from hybrid.motion import ik
import torch

REPO_ROOT = Path(os.environ.get("PHYSICALAI_REPO_ROOT", str(Path(__file__).resolve().parents[2])))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("COLOR16_BASKETS", "farther")

from color16 import adv45_dual_mask as dm
import prompt61
import tilt_rim
from table_memory import TableMemory
from camera.adv45 import VIEW, L
from pilot import tracking
import loop91 as l
import support69
from cue90 import AlignedPrompt
from foodcourt_v2.sam31_worker import Sam31Process
from handoff_r3 import clear_physics, measured_physics
from hybrid.control import GRIP
from hybrid.motion import LIMITS
from hybrid.vision import Reobserve
from color16.layout import SLOTS as V1_SLOTS
from helm_verifier import BowlColorMemory, can_clean_drop_on_timeout, post_release_basket_check, verify_bowl_colors
from network_r3 import choose_r3
from joint_diagnostics import JointTrace, describe_target
from prompt61 import Prompt
from refine.contact import Pinch
from render44 import AA, INK, PINK, WHITE, pixel, render as render44_render, slot_mask as render44_slot_mask
from rtc_r3 import GuidedRTCProcessor
from scan_r3 import DenseR3
from transition72 import TimedPrompt, features as timed_features, signals as timed_signals
from tuning.cues import OnlineGuide, target as cue_target

HERE = Path(__file__).resolve().parent
SCALE = HERE.parent


def clean_sim_env():
    env = l.sim_env()
    env["PYTHONPATH"] = os.pathsep.join(
        p
        for p in env.get("PYTHONPATH", "").split(os.pathsep)
        if p and "adv45-v1-tcp-r3" not in p
    )
    return env


@contextmanager
def launch_simulator(out: Path, sim_script: Path, extra_args: list[str] | None = None):
    s, child = socket.socketpair()
    with s, child:
        s.settimeout(900)
        cmd = [
            "bash",
            "-c",
            'set -e; source scripts/sim_env.sh; exec python -B "$@"',
            "bash",
            str(sim_script),
            "--fd91",
            str(child.fileno()),
            "--dir91",
            str(out),
            "--headless",
            "--enable_cameras",
            *(extra_args or []),
        ]
        proc = subprocess.Popen(
            cmd, pass_fds=(child.fileno(),), env=clean_sim_env(), cwd=l.REPO
        )
        child.close()
        try:
            yield s
            if proc.wait(timeout=180):
                raise RuntimeError("simulator failed")
        finally:
            s.close()
            if proc.poll() is None:
                try:
                    proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    proc.wait(timeout=30)


class PersistentSam31:
    """Fault-tolerant persistent Sam31Process wrapper that respawns once on broken pipe/EOF.

    One scan asks the same question about the same picture twice, at about 0.7 s each.
    The last few answers are kept and reused for an identical picture, prompts and threshold.
    """

    KEEP = 8

    def __init__(self, factory):
        self.factory = factory
        self._proc = factory()
        self._answers = {}
        self.calls = self.reused = 0

    def infer(self, rgb, prompts, threshold):
        key = (rgb.shape, hashlib.sha1(rgb.tobytes()).digest(), repr(prompts), threshold)
        found = self._answers.pop(key, None)
        self.calls += 1
        if found is None:
            found = list(self._ask(rgb, prompts, threshold))
        else:
            self.reused += 1
        self._answers[key] = found
        while len(self._answers) > self.KEEP:
            self._answers.pop(next(iter(self._answers)))
        return [(kind, score, mask.copy()) for kind, score, mask in found]

    def _ask(self, rgb, prompts, threshold):
        try:
            return self._proc.infer(rgb, prompts, threshold)
        except (ConnectionError, EOFError, BrokenPipeError, TimeoutError, OSError):
            self.close()
            self._proc = self.factory()
            return self._proc.infer(rgb, prompts, threshold)

    def close(self):
        if self._proc is not None:
            try:
                self._proc.close()
            finally:
                self._proc = None


class VisionR3:
    def __init__(self, worker, *, persistent_segmenter=None, multi_mode: bool = False):
        self.worker = worker
        self.persistent_segmenter = persistent_segmenter
        self.source = l.SourceMasks(None)
        self.sensor = DenseR3(self.source, multi_mode=multi_mode)

    def scan(self, q, rgb, tick, slots):
        l.check_arm(q[:7])
        if q[7:].sum() < l.GRIP.grip_open_min_m:
            raise l.Reobserve("not open for scan")
        self.source.excluded.clear()
        if self.persistent_segmenter is not None:
            self.source.recorder = l.Recorder(self.persistent_segmenter)
            self.source.slots = slots
            targets = self.sensor.scan_table(rgb, q[:7], tick, slots, lambda: tick)
            return targets, bool(self.sensor.rescued)
        with closing(self.worker()) as segmenter:
            self.source.recorder = l.Recorder(segmenter)
            self.source.slots = slots
            targets = self.sensor.scan_table(rgb, q[:7], tick, slots, lambda: tick)
            return targets, bool(self.sensor.rescued)


def encode_rollout_mp4(frames: list[np.ndarray], out_mp4: Path, fps: int = 30) -> None:
    if not frames:
        return
    h, w = frames[0].shape[:2]
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
        "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
        "-crf", "20", "-preset", "fast",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for fr in frames:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed for {out_mp4}")


def format_report_md(summary: dict) -> str:
    t = summary["totals"]
    lines = [
        f"# Closed-Loop Evaluation Report ({summary['suite']} / {summary['mode']})",
        "",
        f"- **Checkpoint**: `{summary['checkpoint']}` (`{summary['adapter_sha']}`)",
        f"- **Totals**: started={t['started']}/{t['tables']}, entered_zone={t['entered_zone']}, "
        f"closed={t['closed']}, lifted={t['lifted']}, full_success={t['full_success']}/{t['tables']}, "
        f"qualified={t['qualified']}/{t['total_objects']}, wrong_basket={t['wrong_basket']}, "
        f"open_recoveries={t['open_hold_recoveries']}",
        "",
        "| Table | Obj | Color/1st | Err@100mm | Err@50mm | Zone | Close | Lift | Rel | Qual | Stage / Reason |",
        "|---:|---:|---|---:|---:|:---:|:---:|:---:|:---:|---:|---|",
    ]
    for row in summary["trials"]:
        t0 = row["transfers"][0] if row["transfers"] else {}
        e100 = "-" if t0.get("err_at_100mm_mm") is None else f"{t0['err_at_100mm_mm']:.1f}"
        e50 = "-" if t0.get("err_at_50mm_mm") is None else f"{t0['err_at_50mm_mm']:.1f}"
        lines.append(
            f"| {row['trial']:02d} | {row['total_objects']} | {t0.get('selected') or '-'} | "
            f"{e100} | {e50} | {'Y' if t0.get('entered_grasp_zone') else '-'} | "
            f"{'Y' if t0.get('closed') else '-'} | {'Y' if t0.get('lift') else '-'} | "
            f"{'Y' if t0.get('release') else '-'} | {row['qualified']}/{row['total_objects']} | "
            f"`{row['stage']}`: {row.get('reason') or 'ok'} |"
        )
    return "\n".join(lines) + "\n"


def summarize_run(dest: Path, suite: str, mode: str, ckpt: Path, adapter_sha: str, trials: list[dict]) -> dict:
    enriched = []
    for i, row in enumerate(trials, 1):
        official = json.loads((dest / f"score-{i:02}.json").read_text())
        sc = official["score"]
        t0 = row["transfers"][0] if row["transfers"] else {}
        enriched.append(
            dict(
                trial=i,
                total_objects=int(sc["total_objects"]),
                qualified=int(sc["completed_objects"]),
                wrong_basket=int(sc["wrong_basket"]),
                full_success=bool(sc["full_success"]),
                started=bool(row["actions"] > 0),
                entered_zone=bool(t0.get("entered_grasp_zone")),
                closed=bool(t0.get("closed")),
                lifted=bool(t0.get("lift")),
                **row,
            )
        )
    totals = dict(
        tables=len(enriched),
        total_objects=sum(r["total_objects"] for r in enriched),
        started=sum(r["started"] for r in enriched),
        entered_zone=sum(r["entered_zone"] for r in enriched),
        closed=sum(r["closed"] for r in enriched),
        lifted=sum(r["lifted"] for r in enriched),
        qualified=sum(r["qualified"] for r in enriched),
        wrong_basket=sum(r["wrong_basket"] for r in enriched),
        full_success=sum(r["full_success"] for r in enriched),
        open_hold_recoveries=sum(r["open_hold_recoveries"] for r in enriched),
        actions=sum(r["actions"] for r in enriched),
    )
    return dict(
        suite=suite,
        mode=mode,
        checkpoint=str(ckpt),
        adapter_sha=adapter_sha,
        totals=totals,
        trials=enriched,
    )

# Alternating 2D (base yaw + shoulder/elbow reach) offsets matching color16 ADR-2 recovery
_ADR2_OFFSETS = (
    (0.0, 0.0, 0.0),
    (0.03, 0.0, 0.0),
    (-0.03, 0.0, 0.0),
    (0.0, 0.03, -0.04),
    (0.0, -0.03, 0.04),
    (0.04, 0.02, -0.03),
    (-0.04, -0.02, 0.03),
)


class LeanFrameTracker(prompt61.FrameTracker):
    """Front mask for a leaning bowl. The stock tracker reads grip directions off a level mouth."""

    def __init__(self, center):
        super().__init__()
        self.mouth = center

    def start(self, revision, front, selection):
        level_geometry = tracking.geometry
        c = self.mouth
        points = np.column_stack([c[:2] + tilt_rim.GRASP_M * tilt_rim.NORMAL, np.full(24, c[2])])
        center = VIEW.project(c)
        tracking.geometry = lambda mask, cup: (center, VIEW.project(points) - center, tuple(range(24)))
        try:
            super().start(revision, front, selection)
        finally:
            tracking.geometry = level_geometry


class LeanTracker(dm.DualMaskTracker):
    """Wrist mask for a leaning bowl: the ring follows the real rim, the dot is the planned grasp point."""

    def __init__(self, rim, grasp):
        super().__init__()
        self.rim = rim
        self.grasp = grasp

    def paint_wrist(self, wrist_rgb, q7, g, **kw):
        if not g.cue.text.startswith("Pick") or g.choice is None:
            return super().paint_wrist(wrist_rgb, q7, g, **kw)
        # fills the cached centre and grasp point
        super().paint_wrist(wrist_rgb, q7, g, explicit_pick_xyz=self.rim.center, explicit_grasp_xyz=self.grasp)
        turn = tilt_rim.lean(self.rim.deg, self.rim.azimuth)
        c, project = self._pick_center, dm.project_wrist

        def leaning(points, q):
            points = np.asarray(points, dtype=np.float64)
            return project(c + (points - c) @ turn.T if len(points) == 96 else points, q)

        dm.project_wrist = leaning
        try:
            return dm.paint_wrist_dynamic_mask(wrist_rgb, q7, c, self._pick_radius, self._pick_grasp)
        finally:
            dm.project_wrist = project


class DualPromptAdv45(AlignedPrompt):
    """Causal adv45 Front + Wrist dual-mask prompt with zero r3-recipe dependency."""

    def __init__(self, item, pick, placed, *, known_radius: bool = False):
        Prompt.__init__(self, item, pick, placed)
        self.support = support69.Support()
        params = json.loads(Path(TimedPrompt.__init__.__code__.co_filename).with_name("switch.json").read_text())
        self.weights = np.asarray(params["weights"], float)
        if self.weights.shape != (6,) or not np.isfinite(self.weights).all():
            raise ValueError("invalid switch model")
        self.cup = item.kind == "cup"
        self.known_level = int(getattr(item, "est_level", 0))
        self.first_z = None
        self.last_z = None
        self.closed_ticks = 0
        self.display = None
        rim = getattr(item, "lean", None)
        self.wrist_tracker = dm.DualMaskTracker(known_radius=known_radius)
        if rim is not None:
            # Level bowl the planner used; at the raised end it stands higher than the real one.
            mouth = np.array([item.est_x, item.est_y, L.TABLE_Z + tilt_rim.HEIGHT_M + item.est_level * L.BOWL_STACK_STEP])
            self.wrist_tracker = LeanTracker(rim, mouth + tilt_rim.GRASP_M * np.r_[tilt_rim.NORMAL[self.k], 0.0])
            stock, self.tracker = self.tracker, LeanFrameTracker(mouth)
            for name in ("placed", "revision", "phase", "tick"):
                setattr(self.tracker, name, getattr(stock, name))

    def step_causal(self, tick, front, q, previous_grip):
        was_ready = self.ready
        tr = self.tracker
        if (
            q.shape != (9,)
            or not np.isfinite(q).all()
            or previous_grip not in (-1, 1)
            or tick != tr.tick + 1
        ):
            raise Reobserve("invalid causal observation")
        if self.ready:
            if previous_grip > 0:
                self.opened = True
            elif self.opened:
                raise Reobserve("second grasp")
            else:
                self.pinch.guard(q)
            # The tracker accepts consecutive phases only. Keep the place cue
            # through release and withdrawal; the policy sees no phase label.
            phase = min(7, tr.phase + 1) if self.opened else 4
        elif previous_grip < 0:
            if tr.phase < 1:
                raise Reobserve("unobserved grasp")
            width = float(q[7:].sum())
            held = GRIP.grip_empty_min_m < width < 0.012
            self.stable = self.stable + 1 if held else 0
            if (
                self.pinch is None
                and self.stable >= GRIP.confirm_frames
                and tr.phase == 2
            ):
                self.pinch = Pinch(q, self.offset, self.first.mask)
            phase = 3 if self.pinch is not None else 2
        else:
            if tr.phase >= 2:
                raise Reobserve("opened before verified lift")
            phase = 0 if tick == self.origin else 1
        g = tr.update(
            tick,
            front,
            self.revision,
            phase,
            self.k,
            self.first if tick == self.origin else None,
        )
        if phase < 3:
            g = replace(g, point=self.point, axis=self.axis)
        elif phase == 3:
            self.ready = self.pinch.evidence(q, g, tr.shift)
        else:
            g = replace(g, mask=render44_slot_mask(g.cue))

        self.support.observe(g.tick, front, g.cue)
        if g.cue.text != support69.STACK and not g.cue.text.startswith("Pick"):
            g = replace(g, mask=render44_slot_mask(g.cue))

        if not was_ready and previous_grip < 0:
            z = float(timed_signals(q[None], self.cup)[0])
            if not np.isfinite(z):
                raise Reobserve("invalid joint observation")
            if self.first_z is None:
                self.first_z = self.last_z = z
            if self.ready:
                x = timed_features(self.first_z, z, z - self.last_z, self.cup)
                self.ready = bool(x @ self.weights >= 0)
            self.last_z = z

        if previous_grip > 0 or self.tracker.phase >= 4:
            return g, "support"
        self.closed_ticks += 1
        if self.tracker.phase == 2:
            self.display = deepcopy(self.tracker)
            return g, "support"
        moving = self.closed_ticks >= self.CLOSE_TICKS
        g = self.display.update(tick, front, self.revision, 3 if moving else 2, self.k)
        if not moving:
            g = replace(g, point=self.point, axis=self.axis)
        return g, "render44"

    def target_state(self, q, g):
        """Same numbers as the training column. Call after `render_dual` on this frame."""
        return self.wrist_tracker.target_state(q[:7], g, support_offset_px=self.support.offset)

    def render_dual(self, front, wrist, q, g, mode: str):
        if mode == "render44" or g.cue.text != support69.STACK:
            front_out = render44_render(front, g)
            g_out = g
        else:
            OnlineGuide.from_current(g).render(front, g.tick, g.cue)
            center, rim = cue_target(g.cue)
            d = np.asarray(self.support.offset or (0, 0), dtype=np.int32)
            center, rim = center + d, rim + d
            front_out = front.copy()
            for color, width in ((INK, 8), (PINK, 4)):
                for k in range(0, 96, 24):
                    arc = rim[np.arange(k - 7, k + 8) % 96]
                    cv2.polylines(front_out, [arc], False, color, width, AA)
            for radius, color in ((7, INK), (5, WHITE), (3, PINK)):
                cv2.circle(front_out, pixel(center), radius, color, -1, AA)
            mask = np.zeros(front.shape[:2], np.uint8)
            cv2.fillPoly(mask, [rim], 1)
            g_out = replace(g, mask=mask.view(bool))

        wrist_out = self.wrist_tracker.paint_wrist(
            wrist,
            q[:7],
            g_out,
            known_level=self.known_level,
            support_offset_px=self.support.offset,
        )
        return g_out, front_out, wrist_out


# Joint 4 settles up to ~0.04 rad past its target under load near the inner slots.
# Keep commands that far inside LIMITS so the unchanged measured check still holds.
COMMAND_LOW = LIMITS[:, 0].copy()
COMMAND_LOW[3] += 0.04
# Joint 7 can also overshoot. Training actions pass this margin in 0.02% of frames.
COMMAND_HIGH = LIMITS[:, 1].copy()
COMMAND_LOW[6] += 0.02
COMMAND_HIGH[6] -= 0.02
LIMIT_SLIP_RAD = 0.03


def clamp_joint_action_physics(q: np.ndarray, proposed: np.ndarray, *, max_step: float = 0.24) -> np.ndarray:
    """Limit PD target lead (training peak 0.22 rad), then check the full joint sweep."""
    q7 = np.asarray(q, dtype=np.float64)[:7]
    target = np.asarray(proposed, dtype=np.float64)[:7]
    grip = 1.0 if float(proposed[7]) >= 0.0 else -1.0
    if not np.isfinite(target).all():
        return np.r_[q7, grip].astype(np.float32)

    delta = np.clip(target - q7, -max_step, max_step)
    for scale in (1.0, 0.5, 0.25, 0.0):
        cand = np.clip(q7 + scale * delta, COMMAND_LOW, COMMAND_HIGH)
        if clear_physics(np.stack([q7, cand])):
            return np.r_[cand, grip].astype(np.float32)
    return np.r_[q7, grip].astype(np.float32)


class JointActorAdv45:
    """Native 8D Joint-Space LeRobot Pi0.5 actor with Dual-View Front+Wrist Dynamic Mask."""

    def __init__(
        self,
        checkpoint: Path,
        device: str = "cuda",
        *,
        pick_horizon: int = 16,
        place_horizon: int = 12,
        near_horizon: int = 4,
        hover_horizon: int = 0,
        grasp_horizon: int = 0,
        place_hover_horizon: int = -1,
        release_horizon: int = 0,
        rtc: bool = False,
        rtc_delay: int = 0,
        rtc_horizon: int = 8,
        rtc_weight: float = 5.0,
        known_radius: bool = False,
        compile_model: bool = False,
    ):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy
        from lerobot.policies.rtc.configuration_rtc import RTCConfig

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

        ckpt = Path(checkpoint).resolve()
        cfg = PreTrainedConfig.from_pretrained(str(ckpt))
        cfg.device = device
        cfg.compile_model = False
        cfg.gradient_checkpointing = False

        self.policy = PI05Policy.from_pretrained(str(ckpt), config=cfg)
        self.policy.to(device).requires_grad_(False).eval()
        self.known_radius = bool(known_radius)
        self.rtc_enabled = bool(rtc)
        self.rtc_delay = int(rtc_delay)
        self.rtc_horizon = int(rtc_horizon)
        if self.rtc_enabled:
            self.policy.config.rtc_config = RTCConfig(
                enabled=True,
                execution_horizon=self.rtc_horizon,
                max_guidance_weight=float(rtc_weight),
            )
            proc = GuidedRTCProcessor(
                execution_horizon=self.rtc_horizon,
                max_guidance_weight=float(rtc_weight),
                schedule="exp",
                guide_dims=7,
            )
            self.policy.rtc_processor = proc
            self.policy.model.rtc_processor = proc
        size = self.policy.config.input_features["observation.state"].shape[0]
        if size not in (9, 9 + dm.TARGET_DIM):
            raise ValueError(f"unsupported state size {size}")
        self.uses_target = size == 9 + dm.TARGET_DIM
        if compile_model and str(device).startswith("cuda"):
            self.policy.model.sample_actions = torch.compile(
                self.policy.model.sample_actions, mode="default", dynamic=True
            )
        self.pre, self.post = make_pre_post_processors(
            policy_cfg=self.policy.config,
            pretrained_path=str(ckpt),
            preprocessor_overrides={"device_processor": {"device": device}},
        )
        self.device = torch.device(device)
        self.pick_horizon = int(pick_horizon)
        self.place_horizon = int(place_horizon)
        self.near_horizon = int(near_horizon)
        self.hover_horizon = int(hover_horizon)
        self.grasp_horizon = int(grasp_horizon)
        self.place_hover_horizon = int(place_hover_horizon)
        self.release_horizon = int(release_horizon)
        self.max_horizon = max(
            self.pick_horizon,
            self.place_horizon,
            self.near_horizon,
            self.hover_horizon,
            self.grasp_horizon,
            self.place_hover_horizon,
            self.release_horizon,
        )
        self.prompt: DualPromptAdv45 | None = None
        self.grip = 1
        self.command: str | None = None
        self._chunk: np.ndarray | None = None
        self._raw_chunk: torch.Tensor | None = None
        self._chunk_idx = 0
        self.last_front_vis: np.ndarray | None = None
        self.last_wrist_vis: np.ndarray | None = None
        self.stats = dict(n_infer=0, t_infer_s=0.0, t_render_s=0.0)

    uses_target = False  # set from the checkpoint's state size

    def _clear_chunk(self):
        self._chunk = None
        self._raw_chunk = None
        self._chunk_idx = 0

    def begin(self, item, pick, placed):
        self.grip = 1
        self.command = None
        self._clear_chunk()
        self.prompt = DualPromptAdv45(item, pick, placed, known_radius=getattr(self, "known_radius", False))

    def infer_batch(
        self,
        fronts: list[np.ndarray],
        wrists: list[np.ndarray],
        qs: list[np.ndarray],
        commands: list[str],
        horizon: int | None = None,
        targets: list[np.ndarray] | None = None,
        prev_chunk_left_over: torch.Tensor | None = None,
    ) -> np.ndarray:
        """Batched Pi0.5 chunk inference for B environments -> shape (B, H, 8)."""
        t0 = perf_counter()
        bsz = len(fronts)
        h_keep = int(horizon or self.max_horizon)
        ctx = torch.no_grad() if getattr(self, "rtc_enabled", False) else torch.inference_mode()
        with ctx:
            front_t = torch.from_numpy(np.stack(fronts, axis=0)).permute(0, 3, 1, 2).float().div_(255.0)
            wrist_t = torch.from_numpy(np.stack(wrists, axis=0)).permute(0, 3, 1, 2).float().div_(255.0)
            states = np.stack(qs, axis=0)
            if self.uses_target:
                if targets is None:
                    raise ValueError("this checkpoint needs the target-relative state")
                states = np.concatenate((states, np.stack(targets, axis=0)), axis=1)
            state_t = torch.as_tensor(states, dtype=torch.float32)
            raw_obs = {
                "observation.images.front": front_t,
                "observation.images.wrist": wrist_t,
                "observation.state": state_t,
                "task": commands if bsz > 1 else commands[0],
            }
            batch = self.pre(raw_obs)
            rtc_kw = {}
            if getattr(self, "rtc_enabled", False):
                rtc_kw = dict(
                    prev_chunk_left_over=prev_chunk_left_over,
                    inference_delay=self.rtc_delay,
                    execution_horizon=self.rtc_horizon,
                )
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                raw_full = self.policy.predict_action_chunk(batch, **rtc_kw)  # (B, 50, 8)
            if getattr(self, "rtc_enabled", False) and bsz == 1:
                self._raw_chunk = raw_full.detach()
            raw_cpu = raw_full[:, :h_keep].float().cpu()
            # Unnormalize only the needed horizon slice (H <= 20 instead of 50)
            steps = [self.post(raw_cpu[:, k]) for k in range(raw_cpu.shape[1])]
            out = torch.stack(steps, dim=1).detach().cpu().numpy().astype(np.float64)
        self.stats["n_infer"] += 1
        self.stats["t_infer_s"] += perf_counter() - t0
        return out

    def _infer_chunk(self, front_rgb: np.ndarray, wrist_rgb: np.ndarray, q: np.ndarray, command: str, target=None) -> np.ndarray:
        prev_left = None
        if command != self.command:
            self.policy.reset()
            self.command = command
            self._clear_chunk()
        elif getattr(self, "rtc_enabled", False) and self._raw_chunk is not None:
            if self._chunk_idx < self._raw_chunk.shape[1]:
                prev_left = self._raw_chunk[:, self._chunk_idx :, :]
        targets = None if target is None else [target]
        return self.infer_batch(
            [front_rgb], [wrist_rgb], [q], [command], targets=targets, prev_chunk_left_over=prev_left
        )[0]

    def act(
        self,
        tick: int,
        front: np.ndarray,
        wrist: np.ndarray,
        q: np.ndarray,
        *,
        near_contact: bool = False,
        hovering: bool = False,
        too_high: bool = False,
        close_allowed: bool = True,
        released: bool = False,
        record_vis: bool = False,
        diagnostic=None,
    ):
        assert self.prompt is not None
        q = np.asarray(q, dtype=np.float64)
        guide, render_mode = self.prompt.step_causal(tick, front, q, self.grip)
        if self.uses_target:
            self.prompt.wrist_tracker.track(q[:7], guide)
        command = guide.cue.text
        if command != self.command:
            self._clear_chunk()

        base_h = self.pick_horizon if command.startswith("Pick") else self.place_horizon
        # Demonstrations dwell above the target before descending. A single-frame
        # policy replanned inside that dwell restarts it, so finish the chunk.
        if near_contact:
            # Closing is typically 8-32 steps into a chunk predicted at grasp height.
            # Pre-open settle dwell at basket floor is 5-12 steps (median 5).
            if command.startswith("Pick"):
                near_override = getattr(self, "grasp_horizon", 0)
            else:
                near_override = getattr(self, "release_horizon", 0)
            active_h = near_override or min(base_h, self.near_horizon)
        elif hovering:
            if command.startswith("Pick"):
                hov_h = getattr(self, "hover_horizon", 0)
            else:
                ph = getattr(self, "place_hover_horizon", -1)
                hov_h = getattr(self, "hover_horizon", 0) if ph < 0 else ph
            active_h = max(base_h, hov_h)
        else:
            active_h = base_h
        need_infer = self._chunk is None or self._chunk_idx >= active_h

        if need_infer or record_vis:
            tr0 = perf_counter()
            guide, front_vis, wrist_vis = self.prompt.render_dual(front, wrist, q, guide, render_mode)
            self.stats["t_render_s"] += perf_counter() - tr0
            if record_vis or self.last_front_vis is None:
                self.last_front_vis = front_vis
                self.last_wrist_vis = wrist_vis
        if need_infer:
            if diagnostic is not None:
                diagnostic.inference(tick, front_vis, wrist_vis, command.startswith("Pick"), near_contact)
            extra = (self.prompt.target_state(q, guide),) if self.uses_target else ()
            self._chunk = self._infer_chunk(front_vis, wrist_vis, q, command, *extra)
            self._chunk_idx = 0

        prop = self._chunk[self._chunk_idx].copy()
        self._chunk_idx += 1

        # Gripper hysteresis & mid-air close protection
        want_grip = 1 if float(prop[7]) >= 0.0 else -1
        picking = command.startswith("Pick")
        if diagnostic is not None:
            diagnostic.action(prop, self.grip, picking, close_allowed, self.prompt.ready,
                              released, self._chunk_idx - 1, active_h, guide)
        early = bool(too_high and want_grip != self.grip)
        if early and diagnostic is not None and diagnostic.tick["gate"] in ("close", "open"):
            diagnostic.tick["gate"] = "too_high"
            diagnostic.mask("blocked")
        if want_grip != self.grip:
            invalid = (
                early
                or (want_grip < 0) != picking
                or (want_grip < 0 and (not close_allowed or released))
                or (want_grip > 0 and (not self.prompt.ready or released))
            )
            if invalid:
                prop[7] = float(self.grip)
                if early:  # replan from the measured height so the descent continues
                    self._clear_chunk()
            else:
                self._clear_chunk()

        a = clamp_joint_action_physics(q, prop)
        self.grip = 1 if float(a[7]) >= 0.0 else -1
        return guide, a


def withdrawal_mode(q, opened_ticks, single_only, *, exit_slots=None):
    """Use the first scan-ready observation. Only an obstructed view warrants HOME."""
    if opened_ticks < (12 if single_only else 10):
        return None
    if not clear_physics(q[:7]):
        raise Reobserve("unsafe withdrawal pose")
    if not single_only:
        try:
            l.check_arm(q[:7])
        except Reobserve:
            return "home_fallback" if opened_ticks >= 38 else None
        # A route includes its first pose. A clear camera alone can still leave
        # the fingers inside the planner's just-placed object envelope.
        if exit_slots and not l.clear(q[:7], l.scene_boxes([], exit_slots, compact=True)):
            if opened_ticks >= 38:  # give up the policy's own exit, not the rest of the table
                return "home_fallback"
            return "wait_placed"
    return "policy"


SHUT_LIFT_M = 0.08
WEDGED_M = 0.058  # open fingers read 55.8-56.5 mm; a cup held from the inside pushes them past 62 mm
CARRY_TICKS = 420  # over 776 good transfers the longest took 354 ticks from lift to release


def is_wedged(q):
    """An object spreads the open fingers apart or keeps them from opening."""
    width = float(np.asarray(q)[7:].sum())
    return width > WEDGED_M or width < float(GRIP.grip_open_min_m)


def straight_up(q, rise, step_cap):
    """Joint steps that raise the hand without moving it sideways. Stops early at a joint limit."""
    q = np.asarray(q, dtype=np.float64)[:7]
    nodes, rot, _ = l.fk(q)
    tip, yaw = nodes[0, -1], float(np.arctan2(rot[0, 1, 0], rot[0, 0, 0]))
    out, last = [], q
    for dz in np.arange(0.01, rise + 1e-9, 0.01):
        try:
            goal = ik(last, tip + [0, 0, dz], yaw, 0.0, reserve=True)
        except l.Blocked:
            break
        n = max(1, int(np.ceil(abs(goal - last).max() / step_cap)))
        out += [last + (goal - last) * k / n for k in range(1, n + 1)]
        last = goal
    return out


def is_limit_slip(q):
    """True if a joint is a hair past its limit and nothing else is wrong. Moving back is then safe."""
    q7 = np.asarray(q, dtype=np.float64)[:7]
    inside = np.clip(q7, LIMITS[:, 0], LIMITS[:, 1])
    over = float(abs(q7 - inside).max())
    return bool(0.0 < over <= LIMIT_SLIP_RAD and clear_physics(inside))


def retreat_commands(q, *, jitter_idx, n_ticks, step_cap, shut_lift_m=0.0):
    """Joint path to HOME. With `shut_lift_m` the empty fingers first rise that far, shut and
    straight up: moving sideways or opening inside a cup wedges it on the hand.
    """
    q_start = np.asarray(q, dtype=np.float64)[:7]
    if shut_lift_m > 0:
        for q_cmd in straight_up(q_start, shut_lift_m, step_cap):
            yield np.r_[q_cmd, -1.0].astype(np.float32)
            q_start = q_cmd
    q_goal = l.HOME.copy()
    if jitter_idx > 0:
        dj1, dj2, dj4 = _ADR2_OFFSETS[jitter_idx % len(_ADR2_OFFSETS)]
        q_goal[0] += dj1
        q_goal[1] += dj2
        q_goal[3] += dj4
        q_goal = np.clip(q_goal, LIMITS[:, 0], LIMITS[:, 1])

    max_dist = float(abs(q_goal - q_start).max())
    steps = max(int(n_ticks), int(np.ceil(max_dist / float(step_cap))) + 3)
    for k in range(1, steps + 1):
        alpha = k / float(steps)
        yield np.r_[(1.0 - alpha) * q_start + alpha * q_goal, 1.0].astype(np.float32)


def smooth_retreat_home(
    move,
    q: np.ndarray,
    status: dict,
    limit: int,
    *,
    jitter_idx: int = 0,
    n_ticks: int = 24,
    step_cap: float = 0.024,
    shut_lift_m: float = 0.0,
    video_frames: list[np.ndarray] | None = None,
):
    """Smooth open-gripper interpolation back to HOME (+ optional ADR-2 2D jitter).

    If the fingers catch an object after an empty grip, it is put back where it stood once.
    """
    rgb = wrist = None
    home = lambda q: retreat_commands(
        q, jitter_idx=jitter_idx, n_ticks=n_ticks, step_cap=step_cap, shut_lift_m=shut_lift_m
    )
    todo, done, put_back = home(q), [], shut_lift_m <= 0
    while status["frames"] + 1 < limit and (a := next(todo, None)) is not None:
        q, rgb, wrist = move(a)
        status["frames"] += 1
        status["actions"] += 1
        done.append(a)
        if video_frames is not None:
            video_frames.append(np.hstack([rgb, wrist]))
        if not put_back and float(q[7:].sum()) > WEDGED_M:
            put_back = True
            status["put_back"] = status.get("put_back", 0) + 1
            down = [np.r_[b[:7], 1.0].astype(np.float32) for b in reversed(done[:-1])]
            shut = [np.r_[done[0][:7], -1.0].astype(np.float32)] * 8
            todo = chain(down, shut, home(done[0]))
    return q, rgb, wrist


def clear_nearby_deferred(deferred_xy, item):
    """Only a nearby removal changes the clutter around a deferred pick."""
    ix, iy = float(item.est_x), float(item.est_y)
    deferred_xy[:] = [
        (dx, dy) for dx, dy in deferred_xy if float(np.hypot(ix - dx, iy - dy)) >= 0.20
    ]


def with_reobservation(action, retreat, budget_left, attempts=2):
    """Run a scan or plan; on a perception/planning failure move to a clear view and retry.

    Only failures cause motion, so a successful scan after placement never forces HOME.
    """
    for k in range(attempts + 1):
        try:
            return action()
        except (Reobserve, l.Blocked):
            if k == attempts or not budget_left():
                raise
            retreat(k)
            if not budget_left():
                raise


class FailureStreaks:
    """Consecutive failed picks per table position, for the planner's last-resort order."""

    LIMIT, SAME_M = 3, 0.055

    def __init__(self):
        self.rows = []  # [x, y, failures, grip bins used]

    def failed(self, item, arc=None):
        used = [] if arc is None else [int(arc)]
        x, y = float(item.est_x), float(item.est_y)
        for row in self.rows:
            if np.hypot(row[0] - x, row[1] - y) < self.SAME_M:
                row[:] = [x, y, row[2] + 1, row[3] + used]
                return
        self.rows.append([x, y, 1, used])

    def succeeded(self, item):
        """A removal within 20 cm changes the clutter, so nearby counts start over."""
        x, y = float(item.est_x), float(item.est_y)
        self.rows = [r for r in self.rows if np.hypot(r[0] - x, r[1] - y) >= 0.20]

    def exhausted(self):
        return [(x, y) for x, y, n, _ in self.rows if n >= self.LIMIT]


def retry_or_defer(item, targets, deferred_xy, retries, max_retries, single_only):
    """Return the next ADR-2 index. Zero denotes a newly deferred target."""
    already_deferred = any(
        np.hypot(item.est_x - dx, item.est_y - dy) < 0.055 for dx, dy in deferred_xy
    )
    if not single_only and len(targets) > 1 and not already_deferred and retries >= min(2, max_retries):
        deferred_xy.append((float(item.est_x), float(item.est_y)))
        return 0
    if retries >= max_retries:
        if single_only:
            raise Reobserve("max ADR-2 retries exceeded")
        # Budget remains: start another round, trying the other targets first.
        deferred_xy[:] = [(float(item.est_x), float(item.est_y))]
        return 0
    return retries + 1


def is_hovering(row, xy_err_mm, z_above_mm, tip, slot_xy):
    """Aligned above the grasp (or carried above the slot) but not yet in contact range."""
    if not row["closed"]:
        return bool(xy_err_mm <= 45.0 and 35.0 < z_above_mm < 130.0)
    if row["lift"] and not row["release"]:
        gap = float(np.hypot(tip[0] - slot_xy[0], tip[1] - slot_xy[1])) * 1000.0
        return bool(gap <= 90.0 and float(tip[2]) > 0.86)
    return False


def is_too_high(row, kind, z_above_mm, blocked):
    """Fingers have not reached the height at which the gripper may change state.

    Cups let go above 25 mm fell over; the gate gives up after 30 blocked ticks.
    High closes are not gated: there the fingers rest on the rim and cannot descend.
    """
    return bool(kind == "cup" and row["closed"] and row["lift"] and not row["release"] and z_above_mm > 25.0 and blocked < 30)


def settle_complete(move, q, rgb, wrist, status, limit, video_frames=None):
    """Hold the measured pose open for 20 ticks within the official episode budget."""
    hold = np.r_[q[:7], 1.0].astype(np.float32)
    status["settle_ticks"] = 0
    for _ in range(20):
        if status["frames"] + 1 >= limit:
            break
        if not clear_physics(np.stack([q[:7], hold[:7]])):
            break
        prev = q
        q, rgb, wrist = move(hold)
        status["frames"] += 1
        status["actions"] += 1
        status["settle_ticks"] += 1
        measured_physics(prev, q)
        if video_frames is not None:
            video_frames.append(np.hstack([rgb, wrist]))
    return q, rgb, wrist


def play_episode_joint(
    move,
    worker,
    actor: JointActorAdv45,
    limit: int,
    path: Path,
    *,
    single_only: bool = False,
    check_placed_exit: bool = False,
    diagnostics: bool = False,
    hover_settle: bool = False,
    height_gate: bool = False,
    risk_dp: bool = False,
    helm_recover: bool = False,
    max_retries: int = 3,
    save_video: bool = False,
    persistent_segmenter=None,
):
    log = JointTrace(path) if diagnostics else None
    rows = []
    video_frames: list[np.ndarray] = []
    status = dict(
        stage="settle",
        frames=0,
        actions=0,
        retries=0,
        open_hold_recoveries=0,
        transfers=rows,
    )
    sensor = VisionR3(
        worker, persistent_segmenter=persistent_segmenter, multi_mode=not single_only
    )
    slots, placed = {}, {}
    deferred_xy: list[tuple[float, float]] = []
    streaks = FailureStreaks()
    memory = TableMemory()
    color_memory = BowlColorMemory()

    def budget_left():
        return not single_only and status["frames"] + 1 < limit

    def step_back(k):
        nonlocal q, rgb, wrist
        status["view_recoveries"] = status.get("view_recoveries", 0) + 1
        if is_wedged(q):
            # Something is wedged on the open fingers. Shut them once so it drops off.
            for g in (-1.0,) * 8 + (1.0,) * 8:
                if not budget_left():
                    break
                q, rgb, wrist = move(np.r_[q[:7], g].astype(np.float32))
                status["frames"] += 1
                status["actions"] += 1
        q, rgb_r, wrist_r = smooth_retreat_home(
            move, q, status, limit, jitter_idx=k, n_ticks=retreat_ticks, step_cap=retreat_cap,
            video_frames=video_frames if save_video else None,
        )
        if rgb_r is not None:
            rgb, wrist = rgb_r, wrist_r

    def scan_filled(held, picked=None):
        """One scan, completed from memory. Fails only if neither offers an object."""
        if single_only:
            return sensor.scan(q, rgb, status["frames"], held)
        # A wedged gripper or an arm in the picture needs a retreat, not a remembered object.
        l.check_arm(q[:7])
        if is_wedged(q):
            raise Reobserve("not open for scan")
        failure = None
        try:
            found, rescued = sensor.scan(q, rgb, status["frames"], held)
        except Reobserve as exc:
            found, rescued, failure = [], True, exc
        found = memory.fill(
            rgb, found, status["frames"], held, picked, lambda: sensor.sensor.proposals(rgb)
        )
        if failure is not None and not found:
            raise failure
        if helm_recover and found:
            found, flips = verify_bowl_colors(rgb, found, color_memory=color_memory)
            if flips:
                status.setdefault("color_flips", []).extend(flips)
        if found or not memory.remaining(held):
            memory.accept(rgb, found, held)
        return found, rescued

    def look(held, back, picked=None):
        """Scan, and look again from another view while the memory says objects are left."""
        looks = 0

        def once():
            nonlocal looks
            looks += 1
            try:
                found, rescued = scan_filled(held, picked)
            except Reobserve:
                if single_only or memory.total is None or memory.remaining(held):
                    raise
                return [], True  # every object is accounted for
            if not found and memory.remaining(held) and looks <= 2 and budget_left():
                memory.log["looked_again"] += 1
                raise Reobserve(f"{memory.remaining(held)} objects unaccounted for")
            return found, rescued

        return with_reobservation(once, back, budget_left)

    q = None
    rgb = wrist = None
    retreat_ticks = 24 if single_only else 16
    retreat_cap = 0.024 if single_only else 0.034
    approach_timeout = 240 if single_only else 180

    with (path / "trace.jsonl").open("x") as trace:
        try:
            for _ in range(60):
                q, rgb, wrist = move(np.r_[l.HOME, 1.0].astype(np.float32))
                status["frames"] += 1
            status["stage"] = "perception"
            if log:
                log.save("initial", rgb, wrist)
            targets, rescued = look(slots, step_back)
            if single_only and len(targets) != 1:
                raise Reobserve(f"RGB targets {len(targets)}")

            consec_retries = 0
            while targets and status["frames"] + 1 < limit:
                if len(rows) >= 64:
                    raise Reobserve("remaining targets at capacity")
                status["stage"] = "reservation"

                def plan_next():
                    return choose_r3(
                        targets,
                        q[:7],
                        status["frames"],
                        placed,
                        slots,
                        deferred_xy=deferred_xy if not single_only else None,
                        exhausted_xy=streaks.exhausted() if not single_only else None,
                        failed=tuple(streaks.rows),
                        risk_dp=risk_dp,
                    )

                def rescan_from_view(k):
                    nonlocal targets, rescued
                    step_back(k)
                    if budget_left():
                        targets, rescued = scan_filled(slots)

                ep, plan, decision = with_reobservation(plan_next, rescan_from_view, budget_left)
                item = l.selected(targets, plan, decision)
                c = plan.place
                slot_xy = V1_SLOTS[c.slot]
                legs = {leg.name: leg for leg in plan.legs}
                pending = {**slots, item.color: [*slots.get(item.color, []), c.slot]}
                align_tip = l.tip(legs["align"].path[-1], plan.offset)

                row = dict(
                    selected=item.color,
                    slot=c.slot,
                    level=int(c.level),
                    arc=int(plan.pick.choice),
                    dp_tier=decision.get("tier", "exact"),
                    lean_deg=decision.get("lean"),
                    lean_grip=decision.get("lean_grip"),
                    rescued_by_dense_r3=rescued,
                    scan_uid=str(item.uid),
                    start=status["actions"],
                    err_at_100mm_mm=None,
                    err_at_50mm_mm=None,
                    entered_grasp_zone=False,
                    grasp_zone_frames=0,
                    closed=False,
                    close_tick=None,
                    close_xy_err_mm=None,
                    close_z_err_mm=None,
                    pinch_ready_tick=None,
                    timed_ready_tick=None,
                    lift=False,
                    release=False,
                    opened=False,
                    withdrawn=False,
                    verified=False,
                    open_hold_recoveries=0,
                    align=align_tip.tolist(),
                    offset=float(plan.offset),
                )
                rows.append(row)
                if log:
                    log.begin(len(rows), row, q, rgb, wrist, targets, item, consec_retries, deferred_xy, decision)
                actor.begin(item, plan.pick, placed)
                before = rgb
                transfer_ticks = 0
                lifted_ticks = 0
                empty_closed_ticks = 0
                opened_ticks = 0
                need_retry = False
                retry_reason = None

                while status["frames"] + 1 < limit:
                    transfer_ticks += 1
                    lifted_ticks += int(row["lift"])
                    grip = actor.grip
                    cur_tip = l.tip(q, plan.offset)
                    d_tip = cur_tip - align_tip
                    xy_err_mm = float(np.linalg.norm(d_tip[:2]) * 1000.0)
                    z_above_mm = float(d_tip[2] * 1000.0)

                    if not row["closed"]:
                        if row["err_at_100mm_mm"] is None and z_above_mm <= 100.0:
                            row["err_at_100mm_mm"] = round(xy_err_mm, 2)
                        if row["err_at_50mm_mm"] is None and z_above_mm <= 50.0:
                            row["err_at_50mm_mm"] = round(xy_err_mm, 2)
                        if xy_err_mm <= 35.0 and abs(z_above_mm) <= 40.0:
                            row["entered_grasp_zone"] = True
                            row["grasp_zone_frames"] += 1
                        if transfer_ticks > approach_timeout:
                            need_retry = True
                            retry_reason = "approach_timeout"
                            break
                    elif not row["lift"]:
                        if float(q[7:].sum()) <= float(GRIP.grip_empty_min_m):
                            empty_closed_ticks += 1
                            if empty_closed_ticks >= 18:
                                need_retry = True
                                retry_reason = "empty_grip"
                                break
                        else:
                            empty_closed_ticks = 0
                        if transfer_ticks > 420:
                            need_retry = True
                            retry_reason = "lift_timeout"
                            break
                    elif not row["release"] and lifted_ticks > CARRY_TICKS:
                        need_retry = True
                        retry_reason = "release_timeout"
                        break

                    status["stage"] = (
                        "withdrawal" if row["release"]
                        else "carry" if row["lift"]
                        else "lift" if grip < 0
                        else "approach"
                    )
                    near_contact = bool(
                        (not row["closed"] and abs(z_above_mm) <= 35.0)
                        or (row["lift"] and not row["release"] and float(cur_tip[2]) <= 0.86)
                    )
                    close_xy_cap = 85.0 if item.kind == "bowl" else 75.0
                    center_dist_mm = float(np.hypot(cur_tip[0] - item.est_x, cur_tip[1] - item.est_y) * 1000.0)
                    within_xy = (xy_err_mm <= close_xy_cap and center_dist_mm <= 110.0) if item.kind == "bowl" else (xy_err_mm <= close_xy_cap)
                    close_allowed = bool(abs(z_above_mm) <= 55.0 and within_xy)

                    tick = status["actions"]
                    too_high = height_gate and is_too_high(row, item.kind, z_above_mm, row.get("high_release_ticks", 0))
                    t0 = perf_counter()
                    try:
                        guide, a = actor.act(
                            tick,
                            rgb,
                            wrist,
                            q,
                            near_contact=near_contact,
                            hovering=is_hovering(row, xy_err_mm, z_above_mm, cur_tip, slot_xy),
                            too_high=too_high,
                            close_allowed=close_allowed,
                            released=row["release"],
                            record_vis=save_video,
                            **({"diagnostic": log} if log else {}),
                        )
                    except Reobserve as exc:
                        retry_reason = f"reobserve: {exc}"
                        if (not single_only or consec_retries < max_retries) and not row["release"]:
                            need_retry = True
                            break
                        raise
                    ms = (perf_counter() - t0) * 1000.0

                    if too_high and row["lift"] and actor._chunk is None and float(a[7]) < 0:
                        row["high_release_ticks"] = row.get("high_release_ticks", 0) + 1
                    first_lift = not row["lift"] and actor.prompt.ready
                    if row["timed_ready_tick"] is None and actor.prompt.ready:
                        row["timed_ready_tick"] = tick
                    row["lift"] |= bool(actor.prompt.ready)

                    edge = grip != (1 if float(a[7]) >= 0.0 else -1)
                    if edge and a[7] < 0:
                        row["close_tick"] = tick
                        row["close_xy_err_mm"] = round(xy_err_mm, 2)
                        row["close_z_err_mm"] = round(z_above_mm, 2)

                    prev = q
                    q, rgb, wrist = move(a)
                    if log:
                        log.observed(prev, a, q, rgb, wrist, xy_err_mm, z_above_mm, center_dist_mm, first_lift)
                        if row["release"] or (edge and a[7] > 0):
                            log.history.append(rgb.copy())
                    if save_video:
                        fv = actor.last_front_vis if actor.last_front_vis is not None else rgb
                        wv = actor.last_wrist_vis if actor.last_wrist_vis is not None else wrist
                        video_frames.append(np.hstack([fv, wv]))
                    status["frames"] += 1
                    status["actions"] += 1
                    row["closed"] |= bool(edge and a[7] < 0)
                    row["release"] |= bool(edge and a[7] > 0)
                    trace.write(
                        json.dumps(
                            dict(t=tick, transfer=len(rows), task=guide.cue.text, ms=round(ms, 2),
                                 **(log.tick if log else {})),
                            allow_nan=False,
                        )
                        + "\n"
                    )
                    try:
                        measured_physics(prev, q)
                    except Reobserve:
                        if single_only or row["release"] or not is_limit_slip(q):
                            raise
                        need_retry = True
                        retry_reason = "joint_limit"
                        break

                    if row["release"]:
                        if float(q[7:].sum()) >= float(GRIP.grip_open_min_m):
                            row["opened"] = True
                            opened_ticks += 1
                        else:
                            opened_ticks = 0
                        mode = withdrawal_mode(
                            q, opened_ticks, single_only, exit_slots=pending if check_placed_exit else None
                        )
                        if mode == "wait_placed":
                            row["exit_wait_ticks"] = row.get("exit_wait_ticks", 0) + 1
                            continue
                        if mode is None:
                            continue
                        row["withdrawal_mode"] = mode
                        row["opened_ticks"] = opened_ticks
                        if mode == "home_fallback":
                            q, rgb_r, wrist_r = smooth_retreat_home(
                                move, q, status, limit, jitter_idx=0, n_ticks=14, step_cap=0.036,
                                video_frames=video_frames if save_video else None,
                            )
                            if rgb_r is not None:
                                rgb, wrist = rgb_r, wrist_r
                            if status["frames"] + 1 >= limit:
                                status.update(stage="deadline", reason="episode budget")
                                break
                        row["withdrawn"] = True
                        break
                else:
                    status.update(stage="deadline", reason="episode budget")
                    break

                if status["stage"] == "deadline":
                    break
                will_clean_drop = bool(
                    need_retry
                    and helm_recover
                    and not single_only
                    and retry_reason == "release_timeout"
                    and can_clean_drop_on_timeout(q, slot_xy)
                )
                if log:
                    log.end(
                        "withdrawn" if (will_clean_drop or not need_retry) else "failure",
                        status["actions"],
                        q,
                        rgb,
                        wrist,
                        retry_reason,
                    )
                if need_retry:
                    if will_clean_drop:
                        # Open stationary over the basket, lift straight up, and book the slot
                        # so the next transfer never double-places onto the dropped object.
                        hold_open = np.r_[np.clip(q[:7], COMMAND_LOW, COMMAND_HIGH), 1.0].astype(np.float32)
                        for _ in range(10):
                            if status["frames"] + 1 >= limit:
                                break
                            prev = q
                            q, rgb, wrist = move(hold_open)
                            status["frames"] += 1
                            status["actions"] += 1
                            if save_video:
                                video_frames.append(np.hstack([rgb, wrist]))
                            try:
                                measured_physics(prev, q)
                            except Reobserve:
                                break
                        for q_up in straight_up(q[:7], SHUT_LIFT_M, retreat_cap):
                            if status["frames"] + 1 >= limit:
                                break
                            prev = q
                            q, rgb, wrist = move(np.r_[q_up, 1.0].astype(np.float32))
                            status["frames"] += 1
                            status["actions"] += 1
                            if save_video:
                                video_frames.append(np.hstack([rgb, wrist]))
                            try:
                                measured_physics(prev, q)
                            except Reobserve:
                                break
                        row["timeout_clean_drop"] = True
                        row["release"] = True
                        row["opened"] = True
                        row["withdrawn"] = True
                        if status["frames"] + 1 >= limit:
                            status.update(stage="deadline", reason="episode budget")
                            break
                        status["stage"] = "rescan"
                        color_memory.clear_removed(item.est_x, item.est_y)
                        after, rescued = look(pending, step_back, item)
                        if log:
                            log.meta["after"] = list(map(describe_target, after))
                        ep.confirm_pick(c.uid)
                        if ep.cue() != c:
                            raise Reobserve("changed reservation")
                        ep.confirm_place(c.uid, c.slot, c.level, True)
                        row["verified"] = True
                        row["basket_check"] = post_release_basket_check(before, rgb, c.slot, c.level)
                        consec_retries = 0
                        clear_nearby_deferred(deferred_xy, item)
                        streaks.succeeded(item)
                        placed, slots, targets = ep.placed, pending, after
                        continue
                    streaks.failed(item, row["arc"])
                    sensor.sensor.failed_xy = tuple((r[0], r[1], tuple(r[3])) for r in streaks.rows)
                    consec_retries = retry_or_defer(
                        item, targets, deferred_xy, consec_retries, max_retries, single_only
                    )
                    row["deferred"] = consec_retries == 0
                    status["retries"] += int(consec_retries > 0)
                    status["open_hold_recoveries"] += 1
                    row["open_hold_recoveries"] += 1
                    q, rgb_r, wrist_r = smooth_retreat_home(
                        move,
                        q,
                        status,
                        limit,
                        jitter_idx=consec_retries,
                        n_ticks=retreat_ticks,
                        step_cap=retreat_cap,
                        shut_lift_m=SHUT_LIFT_M if retry_reason == "empty_grip" and not single_only else 0.0,
                        video_frames=video_frames if save_video else None,
                    )
                    if rgb_r is not None:
                        rgb, wrist = rgb_r, wrist_r
                    if status["frames"] + 1 >= limit:
                        status.update(stage="deadline", reason="episode budget")
                        break
                    status["stage"] = "rescan"
                    targets, rescued = look(slots, lambda k: step_back(k + 1))
                    continue

                if single_only:
                    row["verified"] = True
                    status.update(stage="complete", reason="open and withdrawn")
                    break

                status["stage"] = "rescan"
                color_memory.clear_removed(item.est_x, item.est_y)
                after, rescued = look(pending, step_back, item)
                if log:
                    log.meta["after"] = list(map(describe_target, after))
                ep.confirm_pick(c.uid)
                if ep.cue() != c:
                    raise Reobserve("changed reservation")
                ep.confirm_place(c.uid, c.slot, c.level, True)
                row["verified"] = True
                if helm_recover:
                    row["basket_check"] = post_release_basket_check(before, rgb, c.slot, c.level)
                consec_retries = 0
                clear_nearby_deferred(deferred_xy, item)
                streaks.succeeded(item)
                placed, slots, targets = ep.placed, pending, after
            else:
                if status["stage"] != "deadline":
                    if hover_settle and not targets:
                        q, rgb, wrist = settle_complete(
                            move, q, rgb, wrist, status, limit, video_frames if save_video else None
                        )
                    status.update(stage="complete", reason="all targets cleared")
        except (Reobserve, l.Blocked) as exc:
            status["reason"] = str(exc)
        if log and rows and "end" not in rows[-1].get("diagnostics", {}):
            log.end("stop", status["actions"], q, rgb, wrist, status.get("reason", status["stage"]))

    if not single_only:
        status["memory"] = dict(memory.log, total=memory.total, remaining=memory.remaining(slots))
    if rgb is not None and not cv2.imwrite(str(path / "last.png"), rgb[:, :, ::-1]):
        raise IOError("terminal RGB")
    if actor.last_front_vis is not None and actor.last_wrist_vis is not None:
        vis_pair = np.hstack([actor.last_front_vis, actor.last_wrist_vis])
        cv2.imwrite(str(path / "dual_mask_preview.png"), vis_pair[:, :, ::-1])
    if save_video and video_frames:
        encode_rollout_mp4(video_frames, path / "rollout.mp4", fps=30)
    return status


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", choices=("single16", "multi20"), required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=2260001)
    p.add_argument("--pick-horizon", type=int, default=16)
    p.add_argument("--place-horizon", type=int, default=12)
    p.add_argument("--near-horizon", type=int, default=4)
    p.add_argument("--hover-horizon", type=int, default=0, help="Finish this much of a chunk while dwelling above a target (0: off)")
    p.add_argument("--grasp-horizon", type=int, default=0, help="Chunk steps to execute at grasp height before replanning (0: near horizon)")
    p.add_argument("--place-hover-horizon", type=int, default=-1, help="Place hover horizon override (-1: inherit --hover-horizon)")
    p.add_argument("--release-horizon", type=int, default=0, help="Chunk steps at low place height before replanning (0: near horizon)")
    p.add_argument("--rtc", action="store_true", help="Enable Real-Time Chunking (RTC) guided prefix inpainting on arm joints")
    p.add_argument("--rtc-delay", type=int, default=0, help="RTC hard prefix delay steps (0 in sync sim)")
    p.add_argument("--rtc-horizon", type=int, default=8, help="RTC soft prefix guidance horizon steps")
    p.add_argument("--rtc-weight", type=float, default=5.0, help="RTC maximum guidance weight")
    p.add_argument("--risk-dp", action="store_true", help="Enable tall-stack crossing and adjacent-cup spacing costs in DP")
    p.add_argument("--helm-recover", action="store_true", help="Enable unified top-rim color verification, clean timeout drop/booking, and post-release basket check")
    p.add_argument("--known-radius", action="store_true", help="Use analytical known-radius held-object localization (matches P2 training)")
    p.add_argument("--height-gate", action="store_true", help="Keep descending instead of releasing a cup too high")
    p.add_argument("--settle", action="store_true", help="Hold open for 20 ticks after clearing the table")
    p.add_argument("--max-retries", type=int, default=3)
    p.add_argument("--max-tables", type=int, default=0, help="0=full suite; >0 for smoke test")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile on Pi0.5 denoising")
    p.add_argument("--save-video", action="store_true")
    p.add_argument("--check-placed-exit", action="store_true", help="Probe exit clearance before replanning")
    p.add_argument("--diagnostics", action="store_true", help="Record policy decisions and sparse sensor frames")
    p.add_argument("--fresh-panel", action="store_true", help="multi20: use the second set of 20 tables")
    args = p.parse_args()

    if os.getenv("EXPCTL_STAGE") != "adv45-table":
        raise RuntimeError("simulation via expctl only")

    t_wall0 = perf_counter()
    ckpt = args.checkpoint.resolve()
    dest = args.out.resolve()
    dest.mkdir(parents=True, exist_ok=False)

    t_pol0 = perf_counter()
    actor = JointActorAdv45(
        ckpt,
        device="cuda",
        pick_horizon=args.pick_horizon,
        place_horizon=args.place_horizon,
        near_horizon=args.near_horizon,
        hover_horizon=args.hover_horizon,
        grasp_horizon=args.grasp_horizon,
        place_hover_horizon=args.place_hover_horizon,
        release_horizon=args.release_horizon,
        rtc=args.rtc,
        rtc_delay=args.rtc_delay,
        rtc_horizon=args.rtc_horizon,
        rtc_weight=args.rtc_weight,
        known_radius=args.known_radius,
        compile_model=bool(args.compile),
    )
    t_policy_load_s = perf_counter() - t_pol0
    full_tables = 16 if args.suite == "single16" else 20
    n_tables = full_tables if args.max_tables <= 0 else min(full_tables, int(args.max_tables))
    sim_dir = Path(__file__).resolve().parent
    sim_script = (sim_dir / "sim91.py") if args.suite == "single16" else (sim_dir / "sim143.py")
    if args.fresh_panel:
        if args.suite != "multi20":
            raise ValueError("the fresh panel is multi20 only")
        sim_script = Path(__file__).resolve().parent / "sim_fresh.py"
    persistent_sam = PersistentSam31(lambda: Sam31Process(l.WORKER, l.SAM))

    t_sim_step_s = 0.0
    n_sim_steps = 0
    trials = []
    try:
        try:
            with launch_simulator(dest, sim_script) as sock:
                t_sim_boot_s = perf_counter() - t_wall0 - t_policy_load_s
                for i in range(1, n_tables + 1):
                    t_trial0 = perf_counter()
                    msg = l.read(sock)
                    limit = int(msg["limit"])
                    path = dest / f"trial-{i:02}"
                    path.mkdir()
                    actor.last_front_vis = None
                    actor.last_wrist_vis = None
                    torch.manual_seed(args.seed + i)

                    def _timed_step(a):
                        nonlocal t_sim_step_s, n_sim_steps
                        ts0 = perf_counter()
                        out_obs = l.step(sock, a)
                        t_sim_step_s += perf_counter() - ts0
                        n_sim_steps += 1
                        return out_obs

                    row = play_episode_joint(
                        _timed_step,
                        lambda: Sam31Process(l.WORKER, l.SAM),
                        actor,
                        limit,
                        path,
                        single_only=(args.suite == "single16"),
                        check_placed_exit=args.check_placed_exit,
                        diagnostics=args.diagnostics,
                        hover_settle=args.settle,
                        height_gate=args.height_gate,
                        risk_dp=args.risk_dp,
                        helm_recover=args.helm_recover,
                        max_retries=args.max_retries,
                        save_video=bool(args.save_video),
                        persistent_segmenter=persistent_sam,
                    )
                    (path / "result.json").write_text(
                        json.dumps(row, indent=2, allow_nan=False, default=lambda v: v.item())
                    )
                    l.signal(sock, finish=True)
                    if l.read(sock) != {"finished": i}:
                        raise RuntimeError("episode order mismatch")
                    trials.append(row)
                    dt_trial = perf_counter() - t_trial0
                    print(
                        f"[{args.suite}/joint-dualmask] trial-{i:02d} ({dt_trial:.1f}s) "
                        f"actions={row['actions']} retries={row['retries']} "
                        f"stage={row['stage']} reason={row.get('reason')}",
                        flush=True,
                    )
                if args.max_tables > 0 and n_tables < full_tables:
                    sock.close()
        except RuntimeError as exc:
            if not (args.max_tables > 0 and "simulator failed" in str(exc) and len(trials) == n_tables):
                raise
    finally:
        persistent_sam.close()

    total_wall_s = perf_counter() - t_wall0
    peak_vram_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    profile = dict(
        total_wall_s=round(total_wall_s, 2),
        policy_load_s=round(t_policy_load_s, 2),
        sim_step_s=round(t_sim_step_s, 2),
        n_sim_steps=n_sim_steps,
        sim_ms_per_step=round(1000.0 * t_sim_step_s / max(1, n_sim_steps), 2),
        infer_s=round(actor.stats["t_infer_s"], 2),
        n_infer=actor.stats["n_infer"],
        infer_ms_per_call=round(1000.0 * actor.stats["t_infer_s"] / max(1, actor.stats["n_infer"]), 2),
        render_dual_s=round(actor.stats["t_render_s"], 2),
        policy_peak_vram_mib=peak_vram_mib,
        sam_calls=persistent_sam.calls,
        sam_reused=persistent_sam.reused,
        compiled=bool(args.compile),
        n_tables=n_tables,
    )
    print("PROFILE:", json.dumps(profile), flush=True)
    if args.max_tables <= 0:
        summary = summarize_run(dest, args.suite, "joint-dualmask", ckpt, "full-param-ema", trials)
        summary["profile"] = profile
        (dest / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        (dest / "REPORT.md").write_text(format_report_md(summary))
        print("SUMMARY TOTALS:", summary["totals"], flush=True)
    else:
        (dest / "smoke_profile.json").write_text(json.dumps(dict(profile=profile, trials=trials), indent=2) + "\n")


if __name__ == "__main__":
    main()
