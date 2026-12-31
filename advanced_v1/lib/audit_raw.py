"""Read-back verification for a closed, single-lane raw pilot. No publication."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from color16.raw_episode import read


def audit(folder):
    steps = json.loads((folder / 'diagnostic.json').read_text())['steps']
    rows = [json.loads(s) for s in (folder / 'transitions.jsonl').read_text().splitlines()]
    arrays = read(folder / 'raw', steps)
    for key in ['joint_pos', 'action']:
        if not np.isfinite(arrays[key]).all():
            raise ValueError(f"nonfinite {key}")
    with np.load(folder / 'release_trace.npz') as trace:
        actions = trace['actions']
        order = trace['order']
        if actions.shape != (steps, 2) or trace['reset']:
            raise ValueError("wrong action count or reset")
        boundaries = [0, *(1 + np.flatnonzero(np.any(actions[1:] != actions[:-1], axis=1)))]
        if boundaries != [r['step'] for r in rows]:
            raise ValueError("missing transitions")
        for row in rows:
            t = row['step']
            index, phase = actions[t]
            if (row['index'], row['phase'], row['uid']) != (index, phase, order[index]):
                raise ValueError(f"label mismatch at {t}")
            for cam in ('front', 'wrist'):
                with Image.open(folder / f"{t:04d}_{cam}.png") as image:
                    if not np.array_equal(arrays[cam][t], np.asarray(image)):
                        raise ValueError(f"{cam} frame mismatch at {t}")
        if not np.allclose(trace['finger_joints_m'][:-1], arrays['joint_pos'][:, -2:], atol=1e-5):
            raise ValueError("joint state timing or order mismatch")
    return dict(steps=steps, matched_snapshots=2*len(rows), training_ready=False)


if __name__ == '__main__':
    import sys
    print(audit(Path(sys.argv[1])))
