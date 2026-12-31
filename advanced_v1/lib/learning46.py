"""CPU-testable Pi0.5 preprocessing and supervision. No weights loaded here."""

from dataclasses import dataclass
import json
import math
import numpy as np
import torch
import torch.nn.functional as F
from focus import FrontFocus
import hashlib


def sha(p):
    with p.open("rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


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
