"""Lossless paired RGB + separate guidance, pre-action state, and segment-local windows."""

from collections import Counter
import json
import numpy as np
import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.processor_pi05 import make_pi05_pre_post_processors
from lerobot.processor.normalize_processor import NormalizerProcessorStep
from hybrid.learning import Bins, StateAdapter, labels, chunk
from hybrid.records import DEMO_SCOPE, rows, frames, sha
from hybrid.vision import COMMANDS
from .cues import TrainingReader, VERSION

FRONT = "observation.images.front"
WRIST = "observation.images.wrist"
STATE = "observation.state"
ACTION = "action"
HORIZON = 50
BATCH = 32
SEED = 1217450


def load(p):
    return json.loads(p.read_text())


def config():
    return PI05Config(
        input_features={
            FRONT: PolicyFeature(FeatureType.VISUAL, (3, 480, 640)),
            WRIST: PolicyFeature(FeatureType.VISUAL, (3, 480, 640)),
            STATE: PolicyFeature(FeatureType.STATE, (9,)),
        },
        output_features={ACTION: PolicyFeature(FeatureType.ACTION, (8,))},
        # Keep the pretrained forecast length but never reuse stale guidance.
        chunk_size=HORIZON,
        n_action_steps=1,
        device="cpu",
        dtype="bfloat16",
        gradient_checkpointing=True,
        freeze_vision_encoder=True,
        push_to_hub=False,
    )


def processors(bins, stats):
    pre, post = make_pi05_pre_post_processors(config(), stats)
    (normalizer,) = [s for s in pre.steps if isinstance(s, NormalizerProcessorStep)]
    steps = list(pre.steps)
    steps[steps.index(normalizer)] = StateAdapter(normalizer, bins)
    pre.steps = steps
    return pre, post


def check(root):
    native = root / "native"
    manifest = load(root / "collection.json")
    meta = load(native / "verified.json")
    v = meta["versions"]
    if (
        meta["split"] != "train"
        or v.get("scope") != DEMO_SCOPE
        or v["axis_width"] != 3
        or v["front_camera"] != "adv-front-45-v1"
        or meta["fps"] != 30
        or meta["scene"] != f"adv45-{manifest['seed']}"
        or manifest["scope"] != DEMO_SCOPE
        or manifest["rows"] != meta["frames"]
        or meta["source"] != "native-pre-action"
        or manifest["official"]
        or manifest["policy_evaluation"]
        or v["counts"] != manifest["counts"]
    ):
        raise ValueError("non-collection data")
    for name in (
        "native/verified.json",
        "native/trace.json",
        "lerobot/guide_index.json",
        *(f"native/{k}" for k in meta["files"]),
    ):
        if sha(root / name) != manifest["files"][name]:
            raise ValueError(f"changed episode {name}")
    return meta


class Samples:
    def __init__(self, roots):
        self.roots = roots
        self.meta = [check(p) for p in roots]
        self.readers = [TrainingReader(p / "lerobot", [p / "native"]) for p in roots]
        self.table = []
        self.offsets = []
        states = []
        for i, (m, p) in enumerate(zip(self.meta, roots, strict=True)):
            self.offsets.append(len(self.table))
            data = list(rows(p / "native/frames.parquet"))
            if len(data) != m["frames"] or any(
                t != r["tick"] for t, r in enumerate(data)
            ):
                raise ValueError("frame index")
            states.append(np.asarray([x["state"] for x in data], dtype=np.float32))
            self.table.extend(dict(x, episode=i) for x in data)
        self.weights = labels(self.table)
        self.starts = torch.where(self.weights[:, 1] > 0)[0]
        self.bins = Bins.fit(states, self.meta)
        self.q = torch.from_numpy(np.concatenate(states))
        self.a = torch.tensor([r["action"] for r in self.table], dtype=torch.float32)
        if not torch.isfinite(self.a).all() or not torch.isfinite(self.q).all():
            raise ValueError("invalid demonstration")
        self.stats = {
            k: {"q01": v.quantile(0.01, dim=0), "q99": v.quantile(0.99, dim=0)}
            for k, v in [(STATE, self.q), (ACTION, self.a)]
        }
        self.pre, self.post = processors(self.bins, self.stats)
        self.images = {}

    def describe(self):
        contacts = Counter(
            self.table[t]["command"]
            for t in torch.where(self.weights[:, 0] == 4)[0].tolist()
        )
        starts = Counter(self.table[t]["command"] for t in self.starts.tolist())
        return dict(
            scenes=[m["scene"] for m in self.meta],
            version=VERSION,
            frames=len(self.table),
            near=len(self.starts),
            contacts=dict(contacts),
            queries=dict(starts),
            horizon=HORIZON,
            batch=BATCH,
            steps=len(self.starts) // BATCH,
            seed=SEED,
        )

    def schedule(self):
        desc = self.describe()
        if set(desc["contacts"]) != set(COMMANDS) or desc["steps"] < 2:
            raise ValueError("need all five instructions and multiple steps")
        g = torch.Generator().manual_seed(SEED)
        return self.starts[
            torch.randperm(len(self.starts), generator=g)[: desc["steps"] * BATCH]
        ].reshape(-1, 2, BATCH // 2)

    def decode(self, indices):
        wanted = set(indices.flatten().tolist())
        if not wanted or not wanted.issubset(set(self.starts.tolist())):
            raise ValueError("nonpolicy sample")
        for i, p in enumerate(self.roots):
            offset = self.offsets[i]
            for t, (front, wrist) in enumerate(
                zip(
                    *(
                        frames(p / "native" / name)
                        for name in ("front.mp4", "wrist.mp4")
                    ),
                    strict=True,
                )
            ):
                j = t + offset
                if j not in wanted:
                    continue
                # Clean uint8 only, in process memory. Prompt rendering stays at query time.
                self.images[j] = torch.from_numpy(np.stack((front, wrist))).permute(
                    0, 3, 1, 2
                )
            if t + 1 != self.meta[i]["frames"]:
                raise ValueError("truncated RGB")
        if set(self.images) != wanted:
            raise ValueError("missing sample")

    def item(self, j):
        row = self.table[j]
        front, wrist = self.images[j].float().div_(255)
        t = row["tick"]
        obs = self.readers[row["episode"]].apply(
            dict(
                index=t,
                frame_index=t,
                episode_index=0,
                task=row["command"],
                **{FRONT: front, WRIST: wrist},
            )
        )
        if obs[WRIST] is not wrist:
            raise ValueError("wrist changed")
        return obs[FRONT], wrist

    def batch(self, indices):
        ii = indices.tolist()
        images = list(zip(*(self.item(j) for j in ii), strict=True))
        remaining = self.weights[indices, 1, None].long()
        offset = torch.arange(HORIZON)[None, :]
        pad = offset >= remaining
        ix = indices[:, None] + torch.minimum(offset, remaining - 1)
        view = {k: torch.stack(v) for k, v in zip((FRONT, WRIST), images, strict=True)}
        x = self.pre(
            {
                **view,
                STATE: self.q[indices],
                ACTION: self.a[ix],
                "task": [self.table[j]["command"] for j in ii],
            }
        )
        x.update(index=indices, action_is_pad=pad)
        return x

    def verify(self, indices):
        batch = self.batch(indices)
        action, weight = chunk(
            batch[ACTION], batch["action_is_pad"], indices, self.weights
        )
        torch.testing.assert_close(
            self.post(action)[:, 0], self.a[indices], atol=1e-6, rtol=1e-6
        )
        assert torch.equal(weight > 0, ~batch["action_is_pad"])
        assert torch.equal(action, batch[ACTION])
        return batch


def restore_processors(folder):
    from safetensors.torch import load_file

    info = load(folder / "recipe.json")
    if info["version"] != VERSION or info["norm_sha"] != sha(
        folder / "stats.safetensors"
    ):
        raise ValueError("mismatched preprocessing")
    flat = load_file(str(folder / "stats.safetensors"))
    stats = {k: {q: flat[k + "." + q] for q in ("q01", "q99")} for k in (STATE, ACTION)}
    return processors(Bins.restore(folder, info["bins_sha"]), stats)


def save_processors(samples, folder):
    from safetensors.torch import save_file

    stats = {
        k + "." + q: v for k, inner in samples.stats.items() for q, v in inner.items()
    }
    save_file(stats, str(folder / "stats.safetensors"))
    desc = samples.describe()
    desc.update(
        bins_sha=samples.bins.save(folder), norm_sha=sha(folder / "stats.safetensors")
    )
    (folder / "recipe.json").write_text(json.dumps(desc, indent=2))
