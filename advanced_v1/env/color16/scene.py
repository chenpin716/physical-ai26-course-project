"""Independent Color16 scene; no scoring term or privileged policy observation."""

import gymnasium as gym
from isaaclab.utils import configclass
from isaaclab.managers import ManagerTermBase
from pxr import Gf, UsdGeom, UsdPhysics
import isaaclab.sim as sim
from simulator.tasks.tableware_sorting_multi import (
    tableware_sorting_multi_env_cfg as base,
)
from color16.layout import sample, BINS, L

TASK_ID = "Diagnostic-Color16-Scene-v0"
COLORS = {
    "black": (0.05, 0.05, 0.05),
    "gray": (0.35, 0.35, 0.35),
    "orange": (0.86, 0.27, 0.055),
    "white": (0.94, 0.94, 0.94),
}
NAMES = tuple(f"{c}_{k}" for c in COLORS for k in range(4))


def template(uid):
    return "bowl_0" if uid.startswith(("black_", "gray_")) else "cup_0"


def asset(uid):
    cfg = base._instance(template(uid), NAMES.index(uid))
    cfg.prim_path = "{ENV_REGEX_NS}/Scene/" + uid
    cfg.spawn.visual_material.diffuse_color = COLORS[uid.split("_")[0]]
    return cfg


@sim.clone
def spawn_bin(prim_path, cfg, translation=None, orientation=None):
    name = prim_path.rsplit("/", 1)[1]
    _, _, w, d = BINS[name.split("_")[0]]
    stage = sim.get_current_stage()
    root = UsdGeom.Xform.Define(stage, prim_path)
    root.AddTranslateOp().Set(Gf.Vec3d(*translation))
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim()).CreateKinematicEnabledAttr(True)
    parts = [((w, d, 0.100), (0.0, 0.0, -0.044))]
    for s in (-1, 1):
        parts.extend(
            [
                ((0.008, d, 0.05), (s * (w - 0.008) / 2, 0.0, 0.025)),
                ((w, 0.008, 0.05), (0.0, s * (d - 0.008) / 2, 0.025)),
            ]
        )
    for i, (size, offset) in enumerate(parts):
        box = UsdGeom.Cube.Define(stage, f"{prim_path}/part_{i}")
        box.CreateSizeAttr(1.0)
        box.AddTranslateOp().Set(Gf.Vec3d(*offset))
        box.AddScaleOp().Set(Gf.Vec3f(*size))
        box.CreateDisplayColorAttr([Gf.Vec3f(*base.BASKET_COLORS[name])])
        UsdPhysics.CollisionAPI.Apply(box.GetPrim())
        sim.modify_collision_properties(
            str(box.GetPath()),
            sim.CollisionPropertiesCfg(contact_offset=0.001, rest_offset=0.0),
        )
    return root.GetPrim()


def basket(color):
    cfg = base._basket(color + "_basket")
    cfg.init_state.pos = (*BINS[color][:2], L.TABLE_Z)
    cfg.spawn.func = spawn_bin
    return cfg


@configclass
class ColorScene(base.TablewareSortingSceneCfg):
    white_basket = None
    white_cup = None
    orange_cup = None
    bowl_1 = None
    bowl_2 = None
    knife = None
    fork = None
    green_basket = basket("green")
    red_basket = basket("red")
    locals().update({uid: asset(uid) for uid in NAMES})


class Reset(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.rounds = [0] * env.num_envs
        env.color_layouts = [None] * env.num_envs

    def __call__(self, env, env_ids):
        if env_ids is None:
            import torch

            env_ids = torch.arange(env.num_envs, device=env.device)
        poses = []
        for e in env_ids.tolist():
            layout = sample(
                *env.cfg.color_counts,
                seed=f"{env.cfg.seed}/{e}/{self.rounds[e]}",
                stacks=env.cfg.source_stacks,
            )
            self.rounds[e] += 1
            env.color_layouts[e] = layout
            poses.append(layout.poses())
        for i, uid in enumerate(NAMES):
            obj = env.scene[uid]
            state = obj.data.default_root_state[env_ids].clone()
            (_, offset, bottom) = base._bounds(template(uid))
            for row, targets in enumerate(poses):
                if uid in targets:
                    x, y, z, _ = targets[uid]
                    state[row, :3] = state.new_tensor(
                        (x - offset[0], y - offset[1], z - bottom + 0.002)
                    )
                else:
                    state[row, :3] = state.new_tensor(
                        (8.7, 2.5 + 0.16 * i, 0.008 - bottom)
                    )
            state[:, :3] += env.scene.env_origins[env_ids]
            obj.write_root_pose_to_sim(state[:, :7], env_ids=env_ids)
            obj.write_root_velocity_to_sim(state[:, 7:] * 0, env_ids=env_ids)


@configclass
class ColorCfg(base.TablewareSortingEnvCfg):
    scene: ColorScene = ColorScene(env_spacing=15.0)
    color_counts: tuple = (4, 4, 4, 4)
    source_stacks: tuple | dict | str | None = None
    outer_white_first: bool = False
    space_white_pair: bool = False
    travel_weight: float = 0.0
    tracked_object_names: list[str] = list(NAMES)
    fixed_object_names: list[str] = ["green_basket", "red_basket"]
    record_tableware_signals: bool = False
    object_references: dict = {}

    def __post_init__(self):
        super().__post_init__()
        self.events.reset_tableware.func = Reset

    def task_text(self, env, env_id=0):
        return self.task_description


gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:ColorCfg"},
)
