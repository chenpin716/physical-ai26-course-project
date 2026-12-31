"""Verify the full Pi0.5 module graph and every base tensor shape on CPU."""

import os
from pathlib import Path
import torch
try:
    from transformers.models.siglip import check
except ImportError:
    check = None
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from data46 import config, HORIZON
from model46 import HEAD, TIED
from safetensors import safe_open
from policy90 import runtime
from fetch91 import need

BASE = Path(os.environ.get("PI05_BASE_DIR", "lerobot/pi05_base"))


def preflight():
    need(
        check.check_whether_transformers_replace_is_installed_correctly(),
        "missing Pi0.5 transformer modules",
    )
    spec = runtime()
    cfg = config()
    need(cfg.chunk_size == HORIZON == 50 and cfg.n_action_steps == 1, "action horizon")
    cfg.device = "meta"
    with torch.device("meta"):
        p = PI05Policy(cfg)
    d = p.model.state_dict(keep_vars=True)
    with safe_open(BASE / "model.safetensors", framework="pt") as w:
        need(
            len(w.keys()) == 812
            and set(d) - set(w.keys()) == {TIED}
            and d[HEAD] is d[TIED],
            "base keys",
        )
        need(
            all(
                tuple(w.get_slice(k).get_shape()) == tuple(d[k].shape) for k in w.keys()
            ),
            "base tensor dimensions",
        )
    print("BASE_OK", spec["version"], 812, "horizon", HORIZON)


if __name__ == "__main__":
    preflight()
