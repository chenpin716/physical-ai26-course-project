"""Shared full-motion Pi0.5 input contract. No privileged teacher or planner fields."""

from pathlib import Path
import cv2
from learning46 import Bins, StateAdapter, sha
import json
import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.processor_pi05 import make_pi05_pre_post_processors
from lerobot.processor.normalize_processor import NormalizerProcessorStep

VERSION = "adv45-v1-visual-stack-v1/relative-tcp-rotvec-50-v1"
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


def partitions(n, rank, epochs=3):
    if n < BATCH or rank not in (0, 1):
        raise ValueError("invalid two-rank panel")
    steps = (n + BATCH - 1) // BATCH
    result = []
    for e in range(epochs):
        order = torch.randperm(n, generator=torch.Generator().manual_seed(SEED + e))
        # Balance the last batch over all steps. No dropped contact or duplicate padding.
        result.extend(x[rank::2] for x in torch.tensor_split(order, steps))
    return result


def stats_for(q, a, w):
    if (
        q.shape != (len(a), 9)
        or a.shape != (len(q), HORIZON, 8)
        or w.shape != a.shape[:2]
    ):
        raise ValueError("incompatible tensor shapes")
    if (
        not all(torch.isfinite(x).all() for x in (q, a, w))
        or (w < 0).any()
        or not (w[:, 0] > 0).all()
    ):
        raise ValueError("invalid supervision")
    if ((w[:, :-1] == 0) & (w[:, 1:] > 0)).any() or not (a[..., 6:].abs() == 1).all():
        raise ValueError("invalid padding or binary event")
    # Distant poses have larger displacements. Estimate a separate scale per
    # prediction step. Keep binary channels exactly {-1,1} even for rare edges.
    bounds = []
    for j in range(HORIZON):
        valid = a[w[:, j] > 0, j, :6]
        if not len(valid):
            raise ValueError("unobserved horizon")
        bounds.append(torch.quantile(valid.abs(), 0.99, dim=0).clamp_min(0.0001))
    scale = torch.cat([torch.stack(bounds), torch.ones(HORIZON, 2)], dim=1)
    return {
        STATE: {"q01": q.quantile(0.01, dim=0), "q99": q.quantile(0.99, dim=0)},
        ACTION: {"q01": -scale, "q99": scale},
    }


def model_input(front, wrist, state, commands):
    if (
        front.shape != wrist.shape
        or front.shape != (len(commands), 480, 640, 3)
        or front.dtype != torch.uint8
        or wrist.dtype != torch.uint8
    ):
        raise ValueError("unpaired RGB")
    if state.shape != (len(commands), 9) or not torch.isfinite(state).all():
        raise ValueError("invalid proprioception")
    allowed = {
        "Pick the cup.",
        "Pick the bowl.",
        "Place the cup.",
        "Place the bowl.",
        "Stack the bowl.",
    }
    if not set(commands) <= allowed:
        raise ValueError("invalid command")
    return {
        FRONT: front.permute(0, 3, 1, 2).float() / 255,
        WRIST: wrist.permute(0, 3, 1, 2).float() / 255,
        STATE: state.float(),
        "task": commands,
    }


class Samples:
    def __init__(self, root, spec):
        from safetensors.torch import load_file

        self.root = Path(root)
        if (
            spec.get("scope") != "formal"
            or spec.get("version") != VERSION
            or spec.get("world_size") != 2
        ):
            raise ValueError("unauthorized dataset")
        self.spec = spec
        raw = load_file(self.root / "windows.safetensors")
        if set(raw) != {"state", "action", "weight"}:
            raise ValueError("unexpected tensor")
        self.q, self.a, self.w = [raw[k] for k in ("state", "action", "weight")]
        self.tasks = load(self.root / "commands.json")
        if len(self.tasks) != len(self.q) or len(self.q) != spec["frames"]:
            raise ValueError("misaligned dataset")
        from stream62 import Paired

        self.paired = Paired(self.root, spec)
        self.steps = self.paired.order.steps
        self.stats = stats_for(self.q, self.a, self.w)
        self.bins = Bins.from_array(self.q.numpy())
        self.pre, self.post = processors(self.bins, self.stats)
        cv2.setNumThreads(1)

    def describe(self):
        return dict(self.spec, steps_per_epoch=self.steps)

    def schedule(self, rank):
        return self.paired.order.schedule(rank)

    def batch(self, indices):
        ids = indices.tolist()
        pair = self.paired.get(indices, torch.distributed.get_rank())
        x = model_input(
            pair[:, :, :640],
            pair[:, :, 640:],
            self.q[indices],
            [self.tasks[i] for i in ids],
        )
        x = self.pre({**x, ACTION: self.a[indices]})
        x["window_weight"] = self.w[indices]
        return x


def mass_loss(raw, weight):
    import torch.distributed as dist

    if (
        raw.shape[:2] != weight.shape
        or raw.shape[-1] < 8
        or (weight < 0).any()
        or not (weight.sum() > 0)
    ):
        raise ValueError("invalid flow loss")
    # The first command is executed. Retain supervision of all valid future steps.
    mass = weight.clone()
    mass[:, 0] *= 4
    total = mass.sum()
    world = 1
    if dist.is_initialized():
        dist.all_reduce(total)
        world = dist.get_world_size()
    values = raw[..., :8].float().masked_fill((mass == 0)[..., None], 0)
    dims = (values * mass[..., None]).sum((0, 1)) * world / total
    return dims.mean(), dict(
        arm=dims[:6].mean().detach(), gripper=dims[6:].mean().detach()
    )


def objective(policy, batch):
    from lerobot.policies.pi05.modeling_pi05 import (
        OBS_LANGUAGE_TOKENS,
        OBS_LANGUAGE_ATTENTION_MASK,
    )

    images, vis = policy._preprocess_images(batch)
    losses = policy.model.forward(
        images,
        vis,
        batch[OBS_LANGUAGE_TOKENS],
        batch[OBS_LANGUAGE_ATTENTION_MASK],
        policy.prepare_action(batch),
    )
    loss, metrics = mass_loss(losses, batch["window_weight"])
    return loss + policy.model.focus_penalty, metrics
