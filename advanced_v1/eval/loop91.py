"""V1 20k diagnostic. No planned waypoints enter the action path."""

from collections import deque
from contextlib import closing
import json
import os
from pathlib import Path
import socket
import subprocess
from time import perf_counter

import cv2
import numpy as np
import torch
from camera.adv45 import check_arm
from camera.fusion_review import Recorder
from camera.prepare import WORKER
from camera.table_checks import HOME, SourceMasks, slot_evidence
from connected.horizon import signal, read
from connected.rim import choose, selected
from dense.scan import Dense
from foodcourt_v2.sam31_worker import Sam31Process
from hybrid.control import GRIP
from hybrid.motion import STEP, Blocked, clear, fk, scene_boxes
from hybrid.vision import Reobserve
from probe91 import snapshot, Actor, BASE, OUT, sha, STEP as SNAPSHOT, JOB
from sim91 import HERE, SEED, step

SAM = Path(
    os.environ.get(
        "SAM31_CHECKPOINT",
        str(
            Path.home()
            / ".cache/huggingface/hub/models--facebook--sam3.1/snapshots/daa63191845a41281374e725f4c9e51c7a824460/sam3.1_multiplex.pt"
        ),
    )
)
REPO = Path(
    os.environ.get("PHYSICALAI_REPO_ROOT", str(Path(__file__).resolve().parents[2]))
)
RESULT = OUT / "dev16-r1"


class AuditActor(Actor):
    # Capture the decoded command before any IK or sweep veto.
    def _infer(self, live):
        self.tcp = super()._infer(live)
        return self.tcp


def scan(worker, q, rgb):
    check_arm(q[:7])
    if q[7:].sum() < GRIP.grip_open_min_m:
        raise Reobserve("not open for scan")
    source = SourceMasks(Recorder(worker))
    source.slots = {}
    targets = Dense(source).scan_table(rgb, q[:7], 60, {}, lambda: 60)
    if len(targets) != 1:
        raise Reobserve(f"RGB targets {len(targets)}")
    return targets


def tip(q, offset):
    nodes, rot, _ = fk(q[:7])
    return nodes[0, -1] + offset * rot[0, :, 2]


def check_release(q, goal, offset, event="release"):
    delta = tip(q, offset) - tip(goal, offset)
    if (
        not np.isfinite(delta).all()
        or abs(delta[2]) > 0.04
        or np.linalg.norm(delta[:2]) > 0.035
    ):
        raise Reobserve("premature " + event + " outside RGB reservation")


def measured(q, nxt, boxes, load):
    speed = float(abs(q[:7] - nxt[:7]).max())
    if speed > STEP or not clear(np.stack([q[:7], nxt[:7]]), boxes, load):
        raise Reobserve("measured sweep blocked")


def play(move, worker, activate, limit, path):
    result = dict(
        stage="settle",
        selected=None,
        lift=False,
        release=False,
        opened=False,
        withdrawn=False,
        retries=0,
        peak_rad=0.0,
        actions=0,
        frames=0,
    )
    history = deque(maxlen=6)
    q = None
    with (path / "trace.jsonl").open("x") as trace:
        try:
            for _ in range(60):
                prev = q
                q, rgb, wrist = move(np.r_[HOME, 1].astype(np.float32))
                result["frames"] += 1
            before = rgb
            result["stage"] = "perception"
            with closing(worker()) as segmenter:
                targets = scan(segmenter, q, rgb)
            result["stage"] = "reservation"
            _, plan, decision = choose(targets, q[:7], 60, {}, {})
            item = selected(targets, plan, decision)
            result.update(
                selected=item.color, slot=plan.place.slot, arc=int(plan.pick.choice)
            )
            legs = {leg.name: leg for leg in plan.legs}
            inbound = tuple(scene_boxes(targets, {}, compact=True))
            outbound = tuple(
                scene_boxes([], {item.color: [plan.place.slot]}, compact=True)
            )
            actor = activate()
            actor.begin(item, plan.pick, {}, prev, cue_mode="aligned")
            result["stage"] = "policy"
            for tick in range(limit - 61):
                grip = actor.grip
                # RGB reservation supplies obstacle geometry and vetoes only.
                load = None
                boxes = plan.boxes
                if grip > 0 and not result["release"]:
                    xy = (
                        tip(q, plan.offset)[:2]
                        - tip(legs["align"].path[-1], plan.offset)[:2]
                    )
                    if np.linalg.norm(xy) > 0.035:
                        boxes = inbound
                if result["release"] and not result["opened"]:
                    load = legs["lower"].load
                if grip < 0:
                    load = legs["carry" if actor.prompt.ready else "lift"].load
                start = perf_counter()
                actor.tcp = None
                try:
                    guide, a = actor.act(tick, rgb, wrist, q, boxes, load, transit=True)
                except Reobserve:
                    result["veto"] = dict(
                        q=q.tolist(),
                        grip=int(grip),
                        loaded=load is not None,
                        tcp=None if actor.tcp is None else actor.tcp.tolist(),
                    )
                    raise
                ms = (perf_counter() - start) * 1000
                result["lift"] |= bool(actor.prompt.ready)
                edge = grip != a[7]
                if edge and a[7] < 0:
                    check_release(q, legs["align"].path[-1], plan.offset, "grasp")
                if edge and a[7] > 0:
                    if not actor.prompt.ready or result["release"]:
                        raise Reobserve("release without lift or repeated release")
                    check_release(q, legs["lower"].path[-1], plan.offset)
                result["stage"] = "execution"
                prev = q
                q, rgb, wrist = move(a)
                result["frames"] += 1
                result["actions"] += 1
                result["peak_rad"] = max(
                    result["peak_rad"], float(abs(prev[:7] - q[:7]).max())
                )
                trace.write(
                    json.dumps(
                        dict(
                            t=tick,
                            q=prev.tolist(),
                            action=a.tolist(),
                            after=q.tolist(),
                            task=guide.cue.text,
                            ms=ms,
                            tcp=actor.tcp.tolist(),
                        ),
                        allow_nan=False,
                    )
                    + "\n"
                )
                measured(prev, q, boxes, load)
                if edge and a[7] > 0:
                    result["release"] = True
                if result["release"]:
                    if q[7:].sum() >= GRIP.grip_open_min_m:
                        result["opened"] = True
                        history.append(rgb)
                    else:
                        history.clear()
                    if len(history) == history.maxlen and clear(q[:7], outbound):
                        try:
                            check_arm(q[:7])
                        except Reobserve:
                            pass
                        else:
                            ev = slot_evidence(
                                before, history[0], history[-1], plan.place
                            )
                            result["slot_evidence"] = ev
                            if ev["stable"]:
                                result.update(
                                    withdrawn=True,
                                    stage="complete",
                                    reason="open and stable RGB",
                                )
                                break
                result["stage"] = "policy"
            else:
                result.update(stage="deadline", reason="episode budget")
        except (Reobserve, Blocked) as e:
            result.update(reason=str(e))
    if not cv2.imwrite(str(path / "last.png"), rgb[:, :, ::-1]):
        raise IOError("terminal RGB")
    return result


def credit(row, official):
    if row["frames"] != official["frames"] or official["score"]["total_objects"] != 1:
        raise ValueError("invalid scorer binding")
    score = official["score"]
    correct = official["case"]["color"] == row["selected"]
    full = bool(
        correct
        and row["lift"]
        and row["release"]
        and row["opened"]
        and row["withdrawn"]
        and row["stage"] == "complete"
        and not row["retries"]
        and score["full_success"]
        and not score["wrong_basket"]
    )
    return dict(
        row,
        color=official["case"]["color"],
        correct_selection=correct,
        confirmed_lift=bool(correct and row["lift"]),
        qualified=score["completed_objects"],
        wrong_basket=score["wrong_basket"],
        full=full,
    )


def sim_env():
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        p
        for p in env["PYTHONPATH"].split(os.pathsep)
        if p
        and not any(
            x in p
            for x in ("tf_fork", "/payload", "/review72", "v1flow90", "v1train62")
        )
    )
    return env


def main():
    if os.getenv("EXPCTL_STAGE") != "adv45-table":
        raise RuntimeError("simulation via expctl only")
    folder = snapshot()
    digest = sha(folder / "adapter.safetensors")
    evidence = json.loads((OUT / "probe-r1/summary.json").read_text())
    if (evidence["digest"], evidence["step"], evidence["job_id"]) != (
        digest,
        SNAPSHOT,
        JOB,
    ):
        raise ValueError("probe and candidate differ")
    actor = None

    def activate():
        nonlocal actor
        if actor is None:
            actor = AuditActor.from_checkpoint(BASE, folder)
        else:
            actor.policy.to(actor.device)
        torch.manual_seed(SEED)
        return actor

    RESULT.mkdir()
    s, other = socket.socketpair()
    trials = []
    with s, other:
        s.settimeout(900)
        command = [
            "bash",
            "-c",
            'set -e; source scripts/sim_env.sh; exec python -B "$@"',
            "bash",
            str(HERE / "sim91.py"),
            "--fd91",
            str(other.fileno()),
            "--dir91",
            str(RESULT),
            "--headless",
            "--enable_cameras",
        ]
        proc = subprocess.Popen(
            command, pass_fds=(other.fileno(),), env=sim_env(), cwd=REPO
        )
        other.close()
        try:
            for i in range(1, 17):
                limit = read(s)
                if limit != {"limit": 2700}:
                    raise ValueError("episode budget")
                path = RESULT / f"trial-{i:02}"
                path.mkdir()
                # Keep SAM, Kit and the policy from competing for all VRAM.
                if actor is not None:
                    actor.policy.to("cpu")
                    torch.cuda.empty_cache()
                row = play(
                    lambda a: step(s, a),
                    lambda: Sam31Process(WORKER, SAM),
                    activate,
                    limit["limit"],
                    path,
                )
                (path / "result.json").write_text(
                    json.dumps(row, indent=2, allow_nan=False)
                )
                signal(s, finish=True)
                if read(s) != {"finished": i}:
                    raise RuntimeError("episode order")
                trials.append(row)
                print(i, row, flush=True)
            if proc.wait(timeout=180):
                raise RuntimeError("course sim failed")
        finally:
            s.close()
            if proc.poll() is None:
                try:
                    proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    proc.wait(timeout=30)
    rows = [
        credit(row, json.loads((RESULT / f"score-{i:02}.json").read_text()))
        for i, row in enumerate(trials, 1)
    ]
    report = dict(
        diagnostic_only=True,
        step=SNAPSHOT,
        job_id=JOB,
        digest=digest,
        trials=rows,
        contacts_measured=False,
        totals={
            key: sum(r[key] for r in rows)
            for key in (
                "correct_selection",
                "confirmed_lift",
                "qualified",
                "wrong_basket",
                "retries",
                "full",
                "actions",
            )
        },
    )
    (RESULT / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
