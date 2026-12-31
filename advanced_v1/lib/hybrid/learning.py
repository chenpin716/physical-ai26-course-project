"""CPU-testable Pi0.5 preprocessing and supervision. No weights loaded here."""

from dataclasses import dataclass
import json
import math
import numpy as np
import torch
import torch.nn.functional as F
from focus import FrontFocus
from .records import VERSION, sha, DEMO_SCOPE
from .vision import COMMANDS


def check_splits(manifests):
    scenes = set()
    for m in manifests:
        if (
            m["version"] != VERSION
            or m["source"] != "native-pre-action"
            or m["split"] not in ("train", "validation", "test")
            or m["scene"] in scenes
        ):
            raise ValueError("legacy, synthetic or duplicate scene")
        scenes.add(m["scene"])


@dataclass
class Bins:
    edges: np.ndarray

    def __post_init__(self):
        if (
            self.edges.shape != (7, 257)
            or not np.isfinite(self.edges).all()
            or (np.diff(self.edges) <= 0).any()
        ):
            raise ValueError("invalid quantizer")

    @classmethod
    def fit(cls, states, splits):
        check_splits(splits)
        if len(states) != len(splits) or any(
            m["split"] != "train" or len(q) != m["frames"]
            for q, m in zip(states, splits)
        ):
            raise ValueError("train only")
        return cls.from_array(np.concatenate(states))

    @classmethod
    def from_array(cls, q):
        if q.ndim != 2 or q.shape[1] != 9 or not np.isfinite(q).all():
            raise ValueError("invalid joint states")
        out = []
        for x in q[:, :7].astype(float).T:
            pad = max(0.01 * np.ptp(x), 1e-5)
            h, e = np.histogram(x, bins=2048, range=(x.min() - pad, x.max() + pad))
            c = np.r_[0, np.cbrt(h + 1)].cumsum()
            out.append(np.interp(np.linspace(0, c[-1], 257), c, e))
        return cls(np.array(out))

    def indices(self, q):
        q = np.asarray(q)
        if q.shape[-1] != 9 or not np.isfinite(q).all():
            raise ValueError("state")
        ix = np.stack(
            [
                np.searchsorted(e, x, side="right") - 1
                for e, x in zip(self.edges, np.moveaxis(q[..., :7], -1, 0))
            ],
            -1,
        )
        return ix.clip(0, 255), ((ix < 0) | (ix > 255)).any(-1)

    def inject(self, raw, normalized):
        # Insert between the standard normalizer and Pi05PrepareStateTokenizerProcessorStep.
        if raw.shape != normalized.shape or not torch.isfinite(normalized).all():
            raise ValueError("normalizer")
        codes, overflow = self.indices(raw.detach().cpu().numpy())
        z = normalized.clone()
        z[..., :7] = torch.as_tensor(
            (codes + 0.5) / 128 - 1, device=z.device, dtype=z.dtype
        )
        return z, overflow

    def save(self, folder):
        with (folder / "joint_bins.npy").open("xb") as f:
            np.save(f, self.edges, allow_pickle=False)
        return sha(folder / "joint_bins.npy")

    @classmethod
    def restore(cls, folder, digest):
        p = folder / "joint_bins.npy"
        if sha(p) != digest:
            raise ValueError("quantizer mismatch")
        return cls(np.load(p, allow_pickle=False))


class ProtectedFocus(FrontFocus):
    """Preserve prompt endpoints as well as the original front-only cue gate."""

    def forward(self, tokens, front, language, text_mask, visible, alpha=None):
        r, g, b = front.unbind(1)
        marker = (r > 0.55) & (g > 0.40) & (b < -0.5)
        n = math.isqrt(tokens.shape[1])
        protected = F.adaptive_max_pool2d(marker[:, None].float(), (n, n))
        alpha = (
            protected
            if alpha is None
            else torch.maximum(F.adaptive_avg_pool2d(alpha, (n, n)), protected)
        )
        return super().forward(tokens, front, language, text_mask, visible, alpha)


def attach_focus(policy, path=None):
    from focus import attach

    attach(policy, path)
    original = policy.model.front_focus
    enhanced = ProtectedFocus(original.norm.normalized_shape[0]).to(
        original.score.weight.device
    )
    enhanced.load_state_dict(original.state_dict())
    enhanced.requires_grad_(path is None).train(original.training)
    policy.model.front_focus = enhanced


def labels(rows):
    """Global per-step factors and exclusive ends. Never join equal text across revisions."""
    out = np.zeros((len(rows), 2), np.float32)
    start = 0

    def key(r):
        return r["episode"], r["revision"], r["owner"], r["command"]

    for i, r in enumerate(rows):
        if r["command"] not in COMMANDS or r["owner"] not in ("planner", "policy"):
            raise ValueError("invalid command")
        if (
            i
            and r["episode"] == rows[i - 1]["episode"]
            and r["tick"] != rows[i - 1]["tick"] + 1
        ):
            raise ValueError("missing step")
        if i + 1 < len(rows) and key(r) == key(rows[i + 1]):
            continue
        end = i + 1
        if r["owner"] == "policy":
            grip = np.array([x["action"][7] for x in rows[start:end]])
            edges = np.flatnonzero(np.diff(grip)) + 1
            if (
                len(edges) != 1
                or not np.isin(grip, [-1, 1]).all()
                or grip[0] != (1 if r["command"].startswith("Pick") else -1)
            ):
                raise ValueError("missing or repeated contact")
            t = np.arange(len(grip)) - edges[0]
            out[start:end, 0] = np.select(
                [t == 0, (t >= -12) & (t < 0), (t > 0) & (t <= 6)], [4.0, 2.0, 1.5], 1.0
            )
            out[start:end, 1] = np.arange(end - start, 0, -1)
        start = end
    return torch.from_numpy(out)


def chunk(actions, pad, indices, meta):
    if (
        actions.ndim != 3
        or actions.shape[:2] != pad.shape
        or actions.size(-1) < 8
        or (indices < 0).any()
    ):
        raise ValueError("batch alignment")
    t = torch.arange(actions.size(1), device=actions.device)[None, :]
    limit = meta[indices, 1].long()[:, None]
    valid = (t < limit) & ~pad.bool().cummax(1).values
    if not valid[:, 0].all():
        raise ValueError("not a near-policy query")
    step = torch.minimum(t, valid.sum(1, keepdim=True) - 1)
    ix = indices[:, None] + step
    w = meta[ix, 0] * valid
    return actions.gather(1, step[:, :, None].expand_as(actions)), w


def contact_loss(losses, w):
    if (
        losses.shape[:2] != w.shape
        or losses.shape[-1] < 8
        or (w < 0).any()
        or not (w.sum() > 0)
    ):
        raise ValueError("invalid loss")
    v = losses[:, :, :8].float().masked_fill(w[:, :, None] == 0, 0)
    per_dim = (v * w[:, :, None]).sum((0, 1)) / w.sum()
    return per_dim.mean(), {
        "arm": per_dim[:7].mean().detach(),
        "gripper": per_dim[7].detach(),
    }


def objective(policy, batch, meta):
    from lerobot.policies.pi05.modeling_pi05 import (
        OBS_LANGUAGE_TOKENS,
        OBS_LANGUAGE_ATTENTION_MASK,
    )

    images, vis = policy._preprocess_images(batch)
    action, w = chunk(
        policy.prepare_action(batch),
        batch["action_is_pad"],
        batch["index"].long().reshape(-1),
        meta,
    )
    losses = policy.model.forward(
        images,
        vis,
        batch[OBS_LANGUAGE_TOKENS],
        batch[OBS_LANGUAGE_ATTENTION_MASK],
        action,
    )
    loss, stats = contact_loss(losses, w)
    return loss + policy.model.focus_penalty, stats


def verify_base(folder, approved):
    """Only an explicitly pinned upstream snapshot, no fallback to local EMA or random init."""
    if (
        not approved.get("authorized")
        or approved.get("kind") != "original-pi05"
        or not approved.get("revision")
    ):
        raise ValueError("upstream approval required")
    files = approved["sha256"]
    if "config.json" not in files or not any(k.endswith(".safetensors") for k in files):
        raise ValueError("incomplete upstream pin")
    if any(x.name not in files for x in folder.glob("*.safetensors")) or any(
        sha(folder / k) != v for k, v in files.items()
    ):
        raise ValueError("upstream mismatch")
    if json.loads((folder / "config.json").read_text()).get("type") != "pi05":
        raise ValueError("wrong architecture")


class StateAdapter:
    """Wrap the existing LeRobot normalization step before Pi0.5 prompt preparation."""

    def __init__(self, normalizer, bins):
        self.normalizer = normalizer
        self.bins = bins

    def __call__(self, transition):
        from lerobot.policies.pi05.processor_pi05 import TransitionKey as T

        key = "observation.state"
        raw = transition[T.OBSERVATION][key].clone()
        normalized = self.normalizer(transition)
        state, _ = self.bins.inject(raw, normalized[T.OBSERVATION][key])
        return {**normalized, T.OBSERVATION: {**normalized[T.OBSERVATION], key: state}}


class PromptReader:
    """Lazy random access. Only the current guide and clean observation feed the policy."""

    def __init__(self, root, episodes):
        from functools import lru_cache
        import pyarrow.parquet as pq

        index = json.loads((root / "guide_index.json").read_text())
        if len(episodes) != len(index):
            raise ValueError("missing guides")
        self.paths = []
        self.front_hashes = []
        self.starts = []
        offset = 0
        for i, (p, d) in enumerate(zip(episodes, index)):
            path = p / "guides.parquet"
            if (
                d["episode"] != i
                or sha(path) != d["guides_sha"]
                or sha(p / "verified.json") != d["verified_sha"]
            ):
                raise ValueError("wrong scene or guide digest")
            hashes = None
            meta = json.loads((p / "verified.json").read_text())
            if (
                meta.get("split") == "pilot"
                or meta.get("versions", {}).get("scope") == DEMO_SCOPE
            ):
                if sha(p / "trace.json") != d.get("trace_sha"):
                    raise ValueError("wrong pilot trace")
                entries = json.loads((p / "trace.json").read_text())
                if [r["tick"] for r in entries] != list(range(d["frames"])):
                    raise ValueError("shifted pilot trace")
                hashes = [r["front"] for r in entries]
            self.front_hashes.append(hashes)
            self.paths.append(path)
            self.starts.append(offset)
            offset += d["frames"]
        self.starts.append(offset)

        @lru_cache(maxsize=4)
        def read(episode, group):
            return pq.ParquetFile(self.paths[episode]).read_row_group(group).to_pylist()

        self.read = read

    def apply(self, sample):
        from .records import decode

        i, t = int(sample["episode_index"]), int(sample["frame_index"])
        if (
            not 0 <= i < len(self.paths)
            or not 0 <= t < self.starts[i + 1] - self.starts[i]
            or self.starts[i] + t != int(sample["index"])
        ):
            raise ValueError("shifted training frame")
        group, pos = divmod(t, 128)
        g = decode(self.read(i, group)[pos])
        if g.cue.text != sample["task"]:
            raise ValueError("shifted training cue")
        k = "observation.images.front"
        front = sample[k]
        if (
            front.shape != (3, 480, 640)
            or not torch.isfinite(front).all()
            or front.min() < 0
            or front.max() > 1
        ):
            raise ValueError("expected clean CHW RGB before batching")
        x = (front.permute(1, 2, 0) * 255).round().byte().cpu().numpy()
        if self.front_hashes[i] is not None:
            import hashlib

            if hashlib.sha256(x.tobytes()).hexdigest() != self.front_hashes[i][t]:
                raise ValueError("shifted pilot RGB")
        rendered = g.render(x, t, g.cue)
        return {
            **sample,
            k: torch.from_numpy(rendered).permute(2, 0, 1).to(front) / 255,
        }
