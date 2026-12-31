"""Record raw SAM 3.1 proposals once for saved frames, so scanner changes can be replayed on CPU."""
import argparse, glob, json, os, time
from pathlib import Path
import cv2
import numpy as np

RUNS = Path(os.environ.get("ADV45_RUNS_DIR", str(Path(__file__).resolve().parents[2] / "runs")))
COLOURS = (("black", "black bowl"), ("gray", "gray bowl"), ("orange", "orange cup"), ("white", "white cup"))
TILE = (("bowl", "bowl"), ("black", "black bowl"), ("gray", "gray bowl"))
WINDOWS = ((0, 160, 384, 416), (256, 160, 640, 416))
LOW = 0.20


def frames():
    """Final and first frames of the 15,000-step runs, then older final frames with objects left."""
    new, old = [], []
    for s in sorted(glob.glob(str(RUNS / "v1-*/score-*.json"))):
        run = Path(s).parent
        if "-b1-" not in run.name or not ("dualmask" in run.name or "target" in run.name):
            continue
        i = s[-7:-5]
        last = run / f"trial-{i}" / "last.png"
        o = json.loads(Path(s).read_text())["score"].get("per_object") or {}
        left = sum(v["failure_reason"] == "not_picked_on_table" for v in o.values())
        if not last.is_file() or not o:
            continue
        if "target-j307-015000" in run.name and "20-b1" in run.name:
            new += [last, run / f"trial-{i}" / "observations" / "initial.png"]
        elif left:
            old.append((-left if left < 5 else 0, str(last)))
    old = [Path(p) for _, p in sorted(old)]
    return new + old[:: max(1, len(old) // 80)][:80]


def start_frames():
    out = []
    for r in ("multi20", "fresh20"):
        for t in sorted((RUNS / f"v1-target-j307-015000-{r}-b1-hover48-grasp32-recover").glob("trial-*/observations")):
            starts = sorted(t.glob("*-start.png"))
            out += [t / "initial.png"] + starts[len(starts) // 2 : len(starts) // 2 + 1]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--list", action="store_true")
    p.add_argument("--start-frames", action="store_true", help="first and mid-episode front views")
    p.add_argument("--only", type=Path, nargs="+", help="just these images")
    a = p.parse_args()
    todo = a.only or (start_frames() if a.start_frames else frames())
    print("frames", len(todo), flush=True)
    if a.list:
        return
    import eval_adv45_joint as e
    a.out.mkdir(parents=True)
    sam = e.PersistentSam31(lambda: e.Sam31Process(e.l.WORKER, e.l.SAM))
    start, index = time.time(), []
    try:
        for n, f in enumerate(todo):
            im = cv2.imread(str(f))
            if im is None or im.shape not in ((480, 640, 3), (480, 1280, 3)):
                continue
            im = im[:, :640]
            rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            rows, masks = [], []
            calls = [("full", rgb, COLOURS)]
            for k, (x, y, r, b) in enumerate(WINDOWS):
                crop = np.ascontiguousarray(rgb[y:b, x:r])
                calls += [(f"tile{k}", crop, TILE)]
            for name, img, prompts in calls:
                for c, s, m in sam.infer(img, prompts, LOW):
                    full = m
                    if name.startswith("tile"):
                        x, y, r, b = WINDOWS[int(name[4])]
                        full = np.zeros((480, 640), bool)
                        full[y:b, x:r] = m
                    rows.append([name, c, float(s)])
                    masks.append(np.packbits(full))
            np.savez_compressed(a.out / f"{n:04}.npz", masks=np.array(masks, np.uint8), rows=json.dumps(rows))
            index.append(dict(n=n, frame=str(f)))
            if n % 20 == 0:
                print(n, round(time.time() - start), "s", len(rows), flush=True)
    finally:
        sam.close()
    (a.out / "summary.json").write_text(json.dumps(dict(count=len(index), seconds=time.time() - start, frames=index)))


if __name__ == "__main__":
    main()
