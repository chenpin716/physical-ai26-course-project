"""V2 evaluation env: success = V2 scoring (every active instance in its basket, bowls in one stack)."""

import torch
from isaaclab.managers import TerminationTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply

from simulator.tasks.template.single_arm_franka_cfg import SingleArmFrankaTerminationsCfg

from .layout import CATEGORIES, category_of
from .scoring import score
from .tableware_sorting_multi_env_cfg import ALL_INSTANCES, TablewareSortingMultiEnvCfg, _bounds

EVAL_ROUNDS = 100


def multi_tableware_sorted(env) -> torch.Tensor:
    if not hasattr(env, "_multi_eval_consts"):
        bounds = [_bounds(n) for n in ALL_INSTANCES]
        offsets = torch.tensor([b[1] for b in bounds], device=env.device)
        env._multi_eval_consts = (
            torch.stack((offsets[:, 1], -offsets[:, 0], torch.zeros_like(offsets[:, 0])), dim=-1),
            offsets,
            torch.tensor([b[2] for b in bounds], device=env.device),
            torch.tensor([category_of(n) == "cutlery" for n in ALL_INSTANCES], device=env.device),
            torch.tensor([CATEGORIES.index(category_of(n)) for n in ALL_INSTANCES], device=env.device),
        )
    native, offsets, bottoms, cutlery, cats = env._multi_eval_consts
    data = [env.scene[n].data for n in ALL_INSTANCES]
    pos = torch.stack([d.root_pos_w for d in data], dim=1) - env.scene.env_origins[:, None]
    quat = torch.stack([d.root_quat_w for d in data], dim=1)
    speed = torch.linalg.vector_norm(torch.stack([d.root_lin_vel_w for d in data], dim=1), dim=-1)
    rotated = quat_apply(quat, native.expand_as(pos))[..., :2]
    centre = pos[..., :2] + torch.where(cutlery[:, None], rotated, offsets)
    up = 1.0 - 2.0 * quat[..., 1:3].square().sum(dim=-1)
    active = torch.tensor(
        [[n in (layout.poses if layout else ()) for n in ALL_INSTANCES] for layout in env.multi_layouts],
        device=env.device,
    )
    success, partial, wrong = score(centre, pos[..., 2] + bottoms, up, speed, active, cats)
    env.extras["tableware_sorting_multi"] = {
        "full_success": success, "partial_score": partial, "wrong_basket": wrong, "num_objects": active.sum(dim=-1),
    }
    return success


@configclass
class TablewareMultiEvalTerminationsCfg(SingleArmFrankaTerminationsCfg):
    success = TerminationTermCfg(func=multi_tableware_sorted)


@configclass
class TablewareSortingMultiEvalEnvCfg(TablewareSortingMultiEnvCfg):
    evaluation_rounds: int = EVAL_ROUNDS
    terminations: TablewareMultiEvalTerminationsCfg = TablewareMultiEvalTerminationsCfg()
    record_tableware_signals: bool = False
    rollout_metrics_key: str = "tableware_sorting_multi"

    def __post_init__(self) -> None:
        super().__post_init__()
        # 12 objects at ~35 s each for the FSM; give the policy ~2x.
        self.episode_length_s = 6 * 60
