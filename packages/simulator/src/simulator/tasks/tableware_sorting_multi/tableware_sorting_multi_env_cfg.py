"""V2 multi-instance Tableware Sorting: 0-4 instances per category, table bowl stacks, three 260 x 225 baskets.

Reuses V1's robot, table, camera, lighting and asset helpers by import; V1 files are not modified.
Each episode activates a random subset of a fixed instance pool (``layout.INSTANCE_POOLS``) and parks the
rest on the floor outside both camera views, as V1 does for hidden objects.
"""

import math
import random

import isaaclab.sim as sim_utils
import torch
from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import EventTermCfg, ManagerTermBase
from isaaclab.utils import configclass
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from simulator.tasks.tableware_sorting.tableware_sorting_env_cfg import (
    _STORAGE_BOX_SIZE,
    _UTENSIL_COLLIDERS,
    BASKET_COLORS,
    OBJECT_BOUNDS,
    SCENES,
    TablewareSortingEnvCfg,
    TablewareSortingEventsCfg,
    TablewareSortingSceneCfg,
)

from .layout import (
    BASKET_FLOOR_Z,
    BASKET_POSITIONS,
    BASKET_SIZE,
    CATEGORIES,
    INSTANCE_POOLS,
    TABLE_Z,
    category_of,
    cutlery_kind,
    sample_counts,
    sample_layout,
)

ALL_INSTANCES = tuple(name for c in CATEGORIES for name in INSTANCE_POOLS[c])
_MASS = {"bowls": 0.14, "cups": 0.09, "cutlery": 0.06}
_ASSET = {
    "bowls": "tableware_sorting/objects/Bowl/bowl.usda",
    "cups": "tableware_sorting/objects/Cup/cup.usda",
    "knife": "dining_room/objects/Knife/knife.usd",
    "fork": "dining_room/objects/Fork/fork.usd",
}
_COLOR = {"bowls": (0.24, 0.24, 0.24), "cups": (0.94, 0.94, 0.94)}  # identical instances per category
_TURN = (math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5))
_PARK_X = 8.7


def _bounds(name: str):
    """V1 OBJECT_BOUNDS keyed by asset kind (bowl/cup/knife/fork)."""
    c = category_of(name)
    return OBJECT_BOUNDS["bowl_1" if c == "bowls" else "white_cup" if c == "cups" else cutlery_kind(name)]


@sim_utils.clone
def _spawn_basket_v2(prim_path, cfg, translation=None, orientation=None):
    """V1 basket construction (kinematic body, scaled visual box, convex floor + walls) at the V2 size."""
    stage = sim_utils.get_current_stage()
    root_xf = UsdGeom.Xform.Define(stage, prim_path)
    root_prim = root_xf.GetPrim()
    if translation is not None:
        root_xf.AddTranslateOp().Set(Gf.Vec3d(*translation))
    if orientation is not None:
        w, x, y, z = orientation
        root_xf.AddOrientOp().Set(Gf.Quatf(float(w), float(x), float(y), float(z)))
    UsdPhysics.RigidBodyAPI.Apply(root_prim)
    UsdPhysics.RigidBodyAPI(root_prim).CreateKinematicEnabledAttr(True)
    vis_scale = tuple(0.01 * size / original for size, original in zip(BASKET_SIZE, _STORAGE_BOX_SIZE))
    vis_cfg = cfg.replace(
        func=sim_utils.spawn_from_usd, scale=vis_scale, rigid_props=None,
        collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
    )
    vis_prim = sim_utils.spawn_from_usd(f"{prim_path}/Visual", vis_cfg)
    for prim in Usd.PrimRange(vis_prim):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            prim.RemoveAPI(UsdPhysics.RigidBodyAPI)
        if prim.HasAPI(UsdPhysics.MassAPI):
            prim.RemoveAPI(UsdPhysics.MassAPI)
    width, depth, height = BASKET_SIZE
    center_x, center_y = -0.473 * vis_scale[0], -0.139 * vis_scale[1]
    floor_top, floor_thickness, wall = BASKET_FLOOR_Z - TABLE_Z, 0.100, 0.008
    pieces = [("floor", (width, depth, floor_thickness), (center_x, center_y, floor_top - floor_thickness / 2))]
    for side, sign in (("negative", -1), ("positive", 1)):
        pieces += [
            (f"x_{side}", (wall, depth, height), (center_x + sign * (width - wall) / 2, center_y, height / 2)),
            (f"y_{side}", (width, wall, height), (center_x, center_y + sign * (depth - wall) / 2, height / 2)),
        ]
    for name, (sx, sy, sz), (ox, oy, oz) in pieces:
        cube = UsdGeom.Cube.Define(stage, f"{prim_path}/Collider_{name}")
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(ox, oy, oz))
        cube.AddScaleOp().Set(Gf.Vec3f(sx, sy, sz))
        cube.MakeInvisible()
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        sim_utils.modify_collision_properties(
            str(cube.GetPath()), sim_utils.CollisionPropertiesCfg(contact_offset=0.001, rest_offset=0.0),
        )
    return root_prim


@sim_utils.clone
def _spawn_utensil_v2(prim_path, cfg, translation=None, orientation=None):
    """V1 utensil spawn (box colliders per part), keyed by the instance's kind (knife_0 -> knife)."""
    kind = cutlery_kind(prim_path.rsplit("/", 1)[-1])
    asset = sim_utils.spawn_from_usd(prim_path, cfg.replace(func=sim_utils.spawn_from_usd, mass_props=None),
                                     translation, orientation)
    UsdPhysics.MassAPI.Apply(asset).CreateMassAttr(cfg.mass_props.mass)
    for prim in Usd.PrimRange(asset):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
    scale = UsdGeom.Xformable(asset).GetLocalTransformation()[0].GetLength()
    stage = asset.GetStage()
    for part, dimensions, offset in _UTENSIL_COLLIDERS[kind]:
        cube = UsdGeom.Cube.Define(stage, f"{prim_path}/Collider_{part}")
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(*(v / scale for v in offset)))
        cube.AddScaleOp().Set(Gf.Vec3f(*(v / scale for v in dimensions)))
        cube.MakeInvisible()
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        sim_utils.modify_collision_properties(str(cube.GetPath()), cfg.collision_props)
    return asset


def _basket(name: str) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Scene/{name}",
        init_state=RigidObjectCfg.InitialStateCfg(pos=(*BASKET_POSITIONS[name], TABLE_Z)),
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(SCENES / "living_room/objects/Storage_Box/storage_box.usd"),
            func=_spawn_basket_v2,
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=BASKET_COLORS[name], roughness=0.6),
        ),
    )


def _instance(name: str, index: int) -> RigidObjectCfg:
    c = category_of(name)
    cutlery = c == "cutlery"
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Scene/{name}",
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(_PARK_X, 2.5 + 0.16 * index, 0.008 - _bounds(name)[2]), rot=_TURN if cutlery else (1.0, 0.0, 0.0, 0.0),
        ),
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(SCENES / _ASSET[cutlery_kind(name) if cutlery else c]),
            func=_spawn_utensil_v2 if cutlery else sim_utils.spawn_from_usd,
            mass_props=sim_utils.MassPropertiesCfg(mass=_MASS[c]),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.0015, rest_offset=0.0),
            visual_material=None if cutlery else sim_utils.PreviewSurfaceCfg(diffuse_color=_COLOR[c], roughness=0.5),
        ),
    )


class RandomizeMultiTableware(ManagerTermBase):
    """Draw per-category counts, sample a separated / reachable / visible layout, park unused instances."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._rng = random.Random(f"{env.cfg.seed}:multi_tableware")
        env.multi_layouts = [None] * env.num_envs

    def _layout(self, rng):
        counts = dict(self._env.cfg.fixed_counts) if self._env.cfg.fixed_counts else sample_counts(rng, self._env.cfg.max_per_category)
        while True:
            layout = sample_layout(rng, counts, stack_prob=self._env.cfg.table_stack_prob)
            if layout is not None:
                return layout
            # Too crowded for the reachable table area: drop one instance from the largest category.
            biggest = max(counts, key=counts.get)
            counts[biggest] -= 1

    def __call__(self, env, env_ids: torch.Tensor | None):
        env_ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
        layouts = []
        for env_id in env_ids.tolist():
            layout = self._layout(self._rng)
            env.multi_layouts[env_id] = layout
            layouts.append(layout)
        origins = env.scene.env_origins[env_ids]
        for index, name in enumerate(ALL_INSTANCES):
            obj = env.scene[name]
            state = obj.data.default_root_state[env_ids].clone()
            bottom = _bounds(name)[2]
            (off_x, off_y) = _bounds(name)[1]
            for row, layout in enumerate(layouts):
                if name in layout.poses:
                    x, y, z, yaw = layout.poses[name]
                    if category_of(name) == "cutlery":
                        # Root = footprint centre minus the rotated mesh-centre offset (V1 convention).
                        c, s = math.cos(yaw), math.sin(yaw)
                        x -= c * off_x - s * off_y
                        y -= s * off_x + c * off_y
                        half = (yaw + math.pi / 2) / 2
                        state[row, 3:7] = state.new_tensor((math.cos(half), 0.0, 0.0, math.sin(half)))
                    state[row, :3] = state.new_tensor((x, y, z - bottom + 0.002))
                else:
                    state[row, :3] = state.new_tensor((_PARK_X, 2.5 + 0.16 * index, 0.008 - bottom))
            state[:, :3] += origins
            state[:, 7:] = 0.0
            obj.write_root_pose_to_sim(state[:, :7], env_ids=env_ids)
            obj.write_root_velocity_to_sim(state[:, 7:13], env_ids=env_ids)


@configclass
class TablewareSortingMultiSceneCfg(TablewareSortingSceneCfg):
    green_basket = _basket("green_basket")
    white_basket = _basket("white_basket")
    red_basket = _basket("red_basket")
    # V1-only instances are not spawned in V2 (bowl_1/bowl_2 are reused as V2 pool names).
    white_cup = None
    orange_cup = None
    knife = None
    fork = None
    bowl_0 = _instance("bowl_0", 0)
    bowl_1 = _instance("bowl_1", 1)
    bowl_2 = _instance("bowl_2", 2)
    bowl_3 = _instance("bowl_3", 3)
    cup_0 = _instance("cup_0", 4)
    cup_1 = _instance("cup_1", 5)
    cup_2 = _instance("cup_2", 6)
    cup_3 = _instance("cup_3", 7)
    knife_0 = _instance("knife_0", 8)
    fork_0 = _instance("fork_0", 9)
    knife_1 = _instance("knife_1", 10)
    fork_1 = _instance("fork_1", 11)


@configclass
class TablewareSortingMultiEventsCfg(TablewareSortingEventsCfg):
    reset_tableware = EventTermCfg(func=RandomizeMultiTableware, mode="reset")


@configclass
class TablewareSortingMultiEnvCfg(TablewareSortingEnvCfg):
    scene: TablewareSortingMultiSceneCfg = TablewareSortingMultiSceneCfg(env_spacing=15.0)
    events: TablewareSortingMultiEventsCfg = TablewareSortingMultiEventsCfg()
    task_mode: str = "multi"
    max_per_category: int = 4
    fixed_counts: dict | None = None
    table_stack_prob: float = 0.5
    tracked_object_names: list[str] = list(ALL_INSTANCES)
    object_references: dict = {}
    record_tableware_signals: bool = True  # V2 FSM provides frame_signals() and fine_text()

    def set_bowl_solver_iterations(self, iterations: int) -> None:
        """Per-bowl PhysX solver iterations (nested-stack jitter test); call before gym.make."""
        for name in INSTANCE_POOLS["bowls"]:
            getattr(self.scene, name).spawn.rigid_props = sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=iterations, solver_velocity_iteration_count=4,
            )

    def task_text(self, env, env_id: int = 0) -> str:
        return self.task_description
