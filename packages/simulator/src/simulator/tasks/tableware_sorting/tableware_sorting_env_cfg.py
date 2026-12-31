from dataclasses import replace
import math
import random

import isaaclab.sim as sim_utils
import torch
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.envs.mdp.events import randomize_rigid_body_material
from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg
from isaaclab.utils import configclass
from pxr import Gf, UsdGeom, UsdPhysics

from simulator import ASSETS_ROOT
from simulator.assets.scenes.dining_room import DINING_ROOM_CFG
from simulator.tasks.cutlery_arrangement.cutlery_arrangement_env_cfg import (
    DININGTABLE_USD,
    DININGTABLE_WORLD_POS,
    DININGTABLE_WORLD_ROT,
)
from simulator.tasks.template.single_arm_franka_cfg import (
    SingleArmFrankaEventCfg,
    SingleArmFrankaObservationsCfg,
    SingleArmFrankaTaskEnvCfg,
    SingleArmFrankaTaskSceneCfg,
    SingleArmFrankaTerminationsCfg,
)
from simulator.utils.domain_randomization import randomize_light_conditions

from .tasks import SUPPLEMENT_FULL_MODE, TASK_MODES, evaluation_task_id, make_plan


SCENES = ASSETS_ROOT / "scenes"
TABLE_Z = 0.7092
TABLEWARE_GRIPPER_OPEN = 0.028
SPAWN_X = (6.76, 7.24)
SPAWN_Y_ROWS = ((2.895, 2.905), (3.065, 3.075))
ROBOT_POSITION = (7.0, 2.4, 0.6)
FRONT_POSITION = (7.05, 4.77904, 1.16108)
FRONT_ROTATION = (0.00747, 0.00888, 0.64418, 0.76479)
IDENTITY = (1.0, 0.0, 0.0, 0.0)
TURN = (math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5))
CATEGORY_TO_BASKET = {"bowls": "green_basket", "cups": "red_basket", "cutlery": "white_basket"}
OBJECT_CATEGORIES = {
    "bowl_1": "bowls",
    "bowl_2": "bowls",
    "white_cup": "cups",
    "orange_cup": "cups",
    "knife": "cutlery",
    "fork": "cutlery",
}

# Measured metre bounds after the original Storage_Box root scale of 0.01.
_STORAGE_BOX_SIZE = (0.295643, 0.209114, 0.108651)
BASKET_POSITIONS = {"green_basket": (6.74, 2.72), "white_basket": (7.0, 2.72), "red_basket": (7.26, 2.72)}
BASKET_SIZE = (0.224, 0.155, 0.050)
BASKET_COLORS = {"green_basket": (0.18, 0.62, 0.28), "white_basket": (0.93, 0.92, 0.89), "red_basket": (0.78, 0.18, 0.18)}
# Geometry centre offsets from each basket and each object's root are separate.
BASKET_FLOOR_Z = TABLE_Z + 0.006
BASKET_RIM_Z = TABLE_Z + BASKET_SIZE[2]
# Nominal nested root separation. Confirmed with the contact smoke test.
BOWL_STACK_STEP = 0.034
BASKET_SLOT_OFFSETS = {
    "green_basket": ((0.0, 0.0), (0.0, 0.0)),
    # Tools lie along X. Paired cup handles point along +Y, away from the adjacent cup.
    "white_basket": ((0.0, -0.028), (0.0, 0.028)),
    "red_basket": ((-0.060, 0.0), (0.060, 0.0)),
}

# (half width after rotation, XY centre relative to root, lowest point relative to root)
OBJECT_BOUNDS = {
    "bowl_1": (0.062, (0.0, 0.0), 0.0),
    "bowl_2": (0.062, (0.0, 0.0), 0.0),
    "white_cup": (0.036, (0.0, 0.0), 0.0),
    "orange_cup": (0.036, (0.0, 0.0), 0.0),
    "knife": (0.084, (-0.04202, 0.00027), -0.00344),
    "fork": (0.099, (0.04735, 0.00107), 0.00341),
}


# Nominal half-extents after the default quarter-turn. Cup bounds include the handle.
_CUTLERY_HALF_DEPTH = {"knife": 0.0125, "fork": 0.0140}
CUP_HANDLE_YAW = math.radians(55)
_SPAWN_CLEARANCE = 0.014
_MIN_CENTER_DISTANCE = 0.120


def _footprint(name, delta_yaw):
    half_x, (offset_x, offset_y), _ = OBJECT_BOUNDS[name]
    if name in _CUTLERY_HALF_DEPTH:
        c, s = math.cos(delta_yaw), math.sin(delta_yaw)
        half_y = _CUTLERY_HALF_DEPTH[name]
        return (
            abs(c) * half_x + abs(s) * half_y,
            abs(s) * half_x + abs(c) * half_y,
            (c * offset_x - s * offset_y, s * offset_x + c * offset_y),
        )
    if OBJECT_CATEGORIES[name] == "cups":
        return 0.041, 0.056, (offset_x, offset_y)
    return half_x, half_x, (offset_x, offset_y)


def _sample_row(rng, names, y_range, bounds):
    widths = [bounds[name][0] for name in names]
    steps = [
        max(left + right + _SPAWN_CLEARANCE, _MIN_CENTER_DISTANCE)
        for left, right in zip(widths, widths[1:])
    ]
    spare = SPAWN_X[1] - SPAWN_X[0] - widths[0] - widths[-1] - sum(steps)
    if spare < 0:
        return None
    weights = [rng.expovariate(1.0) for _ in range(len(names) + 1)]
    gaps = [spare * weight / sum(weights) for weight in weights]
    x = SPAWN_X[0] + gaps[0] + widths[0]
    centres = {}
    for name, step, gap in zip(names, (*steps, 0.0), gaps[1:]):
        centres[name] = (x, rng.uniform(*y_range))
        x += step + gap
    return centres


def _rows_have_clearance(rear, front, bounds):
    for first, (x1, y1) in rear.items():
        for second, (x2, y2) in front.items():
            hx1, hy1, _ = bounds[first]
            hx2, hy2, _ = bounds[second]
            if abs(x1 - x2) < hx1 + hx2 + _SPAWN_CLEARANCE and y2 - y1 < hy1 + hy2 + _SPAWN_CLEARANCE:
                return False
    return True


def _occluded(point, box):
    # Intersect the camera ray with the conservative bounds of a foreground object.
    near, far = 0.0, 1.0
    for start, end, (lo, hi) in zip(point, FRONT_POSITION, box):
        direction = end - start
        if abs(direction) < 1e-8:
            if not lo <= start <= hi:
                return False
            continue
        t0, t1 = (lo - start) / direction, (hi - start) / direction
        near = max(near, min(t0, t1))
        far = min(far, max(t0, t1))
        if near > far:
            return False
    return True


def _rear_objects_visible(rear, front, bounds, angles):
    blockers = []
    for name, (x, y) in front.items():
        category = OBJECT_CATEGORIES[name]
        if category != "cutlery":
            hx, hy, _ = bounds[name]
            height = 0.093 if category == "cups" else 0.055
            blockers.append(((x - hx, x + hx), (y - hy, y + hy), (TABLE_Z, TABLE_Z + height)))
    for name, (x, y) in rear.items():
        if name in _CUTLERY_HALF_DEPTH:
            yaw = angles[name]
            dx = OBJECT_BOUNDS[name][0] * math.cos(yaw)
            dy = OBJECT_BOUNDS[name][0] * math.sin(yaw)
            samples = [(x + k * dx, y + k * dy, TABLE_Z + 0.006) for k in (-0.8, -0.4, 0.0, 0.4, 0.8)]
            min_visible = 3
        else:
            z = TABLE_Z + (0.065 if OBJECT_CATEGORIES[name] == "cups" else 0.036)
            samples = [(x - 0.02, y, z), (x, y, z), (x + 0.02, y, z)]
            min_visible = 2
        if sum(not any(_occluded(p, box) for box in blockers) for p in samples) < min_visible:
            return False
    return True


def _sample_layout(rng, names=tuple(OBJECT_CATEGORIES)):
    # Draw headings once per attempt. Reject only the layout inside the inner loop so the 360° heading
    # distribution stays uniform; only redraw headings if a rare double-perpendicular draw cannot fit.
    for _ in range(16):
        angles = {name: rng.uniform(-math.pi, math.pi) for name in names if name in _CUTLERY_HALF_DEPTH}
        bounds = {name: _footprint(name, angles.get(name, 0.0)) for name in names}
        for _ in range(512):
            ordered = rng.sample(names, len(names))
            split = rng.randrange(1, len(names))
            rear = _sample_row(rng, ordered[:split], SPAWN_Y_ROWS[0], bounds)
            front = _sample_row(rng, ordered[split:], SPAWN_Y_ROWS[1], bounds)
            if rear is None or front is None or not _rows_have_clearance(rear, front, bounds):
                continue
            if _rear_objects_visible(rear, front, bounds, angles):
                return {
                    name: (x - bounds[name][2][0], y - bounds[name][2][1], angles.get(name, 0.0))
                    for row in (rear, front)
                    for name, (x, y) in row.items()
                }
    raise RuntimeError("Unable to sample a separated, visible tableware layout")


@sim_utils.clone
def _spawn_basket(prim_path, cfg, translation=None, orientation=None):
    """Spawn a unit-scale basket rigid body: scaled visual Storage_Box + unit-scale convexHull walls/floor."""
    from pxr import Usd, UsdGeom, UsdPhysics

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

    # Purely visual scaled Storage_Box child (all its authored collisions disabled).
    vis_scale = tuple(0.01 * size / original for size, original in zip(BASKET_SIZE, _STORAGE_BOX_SIZE))
    vis_cfg = cfg.replace(
        func=sim_utils.spawn_from_usd,
        scale=vis_scale,
        rigid_props=None,
        collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
    )
    vis_prim = sim_utils.spawn_from_usd(f"{prim_path}/Visual", vis_cfg)
    for prim in Usd.PrimRange(vis_prim):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            prim.RemoveAPI(UsdPhysics.RigidBodyAPI)
        if prim.HasAPI(UsdPhysics.MassAPI):
            prim.RemoveAPI(UsdPhysics.MassAPI)

    # Unit-scale convexHull floor + 4 walls (100 mm deep floor slab puts its midplane 50 mm
    # below the basket floor so PhysX can NEVER eject an object downward through the floor).
    width, depth, height = BASKET_SIZE
    center_x, center_y = -0.473 * vis_scale[0], -0.139 * vis_scale[1]
    floor_top = BASKET_FLOOR_Z - TABLE_Z
    floor_thickness = 0.100
    wall = 0.008
    pieces = [
        ("floor", (width, depth, floor_thickness), (center_x, center_y, floor_top - floor_thickness / 2)),
    ]
    for side, sign in (("negative", -1), ("positive", 1)):
        pieces.extend([
            (f"x_{side}", (wall, depth, height), (center_x + sign * (width - wall) / 2, center_y, height / 2)),
            (f"y_{side}", (width, wall, height), (center_x, center_y + sign * (depth - wall) / 2, height / 2)),
        ])
    for name, (sx, sy, sz), (ox, oy, oz) in pieces:
        cube = UsdGeom.Cube.Define(stage, f"{prim_path}/Collider_{name}")
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(ox, oy, oz))
        cube.AddScaleOp().Set(Gf.Vec3f(sx, sy, sz))
        cube.MakeInvisible()
        prim = cube.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        sim_utils.modify_collision_properties(
            str(prim.GetPath()), sim_utils.CollisionPropertiesCfg(contact_offset=0.001, rest_offset=0.0),
        )
    return root_prim


@sim_utils.clone
def _spawn_diningtable(prim_path, cfg, translation=None, orientation=None):
    """Spawn dining_table.usd using only its clean analytic TopCollider (strip corrupt duplicate mesh-merge colliders)."""
    from pxr import Usd, UsdPhysics

    table = sim_utils.spawn_from_usd(prim_path, cfg.replace(func=sim_utils.spawn_from_usd), translation, orientation)
    for prim in Usd.PrimRange(table):
        if prim.GetName() == "TopCollider":
            continue
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
    return table


def _basket(name: str) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Scene/{name}",
        init_state=RigidObjectCfg.InitialStateCfg(pos=(*BASKET_POSITIONS[name], TABLE_Z)),
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(SCENES / "living_room/objects/Storage_Box/storage_box.usd"),
            func=_spawn_basket,
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=BASKET_COLORS[name], roughness=0.6),
        ),
    )


# Native axes and dimensions in metres, measured from the course meshes.
# Separate handle and blade/tines so the thin shapes can be reached from above.
_UTENSIL_COLLIDERS = {
    "knife": (
        ("handle", (0.019, 0.066, 0.008), (0.002, -0.009, 0.0006)),
        ("blade", (0.011, 0.102, 0.010), (-0.004, 0.0746, 0.0016)),
    ),
    "fork": (
        ("handle", (0.016, 0.138, 0.006), (0.001, -0.0768, 0.0064)),
        ("tines", (0.026, 0.059, 0.009), (0.001, 0.0215, 0.0079)),
    ),
}


# Express the graspable handle interval in metres along the tool's long axis,
# relative to its measured centre. Leave room for the finger along that axis.
CUTLERY_HANDLE_GRASPS = {
    name: (-OBJECT_BOUNDS[name][1][0] - offset[1], dimensions[1] / 2 - 0.012)
    for name, ((_, dimensions, offset), _) in _UTENSIL_COLLIDERS.items()
}


@sim_utils.clone
def _spawn_utensil(prim_path, cfg, translation=None, orientation=None):
    from pxr import Usd

    name = prim_path.rsplit("/", 1)[-1]
    asset = sim_utils.spawn_from_usd(
        prim_path,
        cfg.replace(func=sim_utils.spawn_from_usd, mass_props=None),
        translation,
        orientation,
    )
    UsdPhysics.MassAPI.Apply(asset).CreateMassAttr(cfg.mass_props.mass)
    for prim in Usd.PrimRange(asset):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
    xf = UsdGeom.Xformable(asset)
    scale = xf.GetLocalTransformation()[0].GetLength()
    stage = asset.GetStage()
    for part, dimensions, offset in _UTENSIL_COLLIDERS[name]:
        cube = UsdGeom.Cube.Define(stage, f"{prim_path}/Collider_{part}")
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(*(value / scale for value in offset)))
        cube.AddScaleOp().Set(Gf.Vec3f(*(value / scale for value in dimensions)))
        cube.MakeInvisible()
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        sim_utils.modify_collision_properties(str(cube.GetPath()), cfg.collision_props)
    return asset


def _tableware(name: str, asset: str, xy: tuple[float, float], mass: float, color=None) -> RigidObjectCfg:
    _, (offset_x, offset_y), bottom = OBJECT_BOUNDS[name]
    orientations = {"bowls": IDENTITY, "cups": IDENTITY, "cutlery": TURN}
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Scene/{name}",
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(xy[0] - offset_x, xy[1] - offset_y, TABLE_Z - bottom + 0.002),
            rot=orientations[OBJECT_CATEGORIES[name]],
        ),
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(SCENES / asset),
            func=_spawn_utensil if name in _UTENSIL_COLLIDERS else sim_utils.spawn_from_usd,
            mass_props=sim_utils.MassPropertiesCfg(mass=mass),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.0015, rest_offset=0.0),
            visual_material=None if color is None else sim_utils.PreviewSurfaceCfg(diffuse_color=color, roughness=0.5),
        ),
    )


class RandomizeTableware(ManagerTermBase):
    """Randomize positions and headings while keeping thin objects visible from the front camera."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._rng = random.Random(f"{env.cfg.seed}:tableware_positions")
        self._task_rng = random.Random(f"{env.cfg.seed}:tableware_tasks")
        self._task_count = 0
        env.tableware_plans = [None] * env.num_envs

    def __call__(self, env, env_ids: torch.Tensor | None):
        env_ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
        layouts = []
        mode = env.cfg.task_mode
        for env_id in env_ids.tolist():
            pose_rng = self._rng
            if mode == "benchmark":
                episode = getattr(env, "tableware_rollout_start", 0) + env_id
                task_rng = random.Random(f"{env.cfg.seed}:tableware_tasks:{episode}")
                pose_rng = random.Random(f"{env.cfg.seed}:tableware_positions:{episode}")
                plan = make_plan(evaluation_task_id(episode), task_rng)
            elif mode == "layout":
                plan = None
            else:
                task_ids = TASK_MODES[mode]
                plan = make_plan(
                    task_ids[self._task_count % len(task_ids)], self._task_rng,
                    paired_full=mode == SUPPLEMENT_FULL_MODE,
                )
                self._task_count += 1
            visible = tuple(OBJECT_CATEGORIES) if plan is None else plan.visible
            layout = _sample_layout(pose_rng, visible)
            if plan is not None and len(plan.targets) > 1:
                # Clear tall objects before reaching into the lower grasp points.
                # With two tools, place the longer fork first.
                pick_priority = ("white_cup", "orange_cup", "bowl_1", "bowl_2", "fork", "knife")
                targets = tuple(sorted(plan.targets, key=pick_priority.index))
                plan = replace(plan, targets=targets)
            env.tableware_plans[env_id] = plan
            # Inactive assets remain outside the camera views.
            layout.update({
                name: (8.7, 2.5 + 0.16 * index, 0.0)
                for index, name in enumerate(OBJECT_CATEGORIES)
                if name not in layout
            })
            layouts.append(layout)
        origins = env.scene.env_origins[env_ids]
        for name in OBJECT_CATEGORIES:
            obj = env.scene[name]
            state = obj.data.default_root_state[env_ids].clone()
            poses = state.new_tensor([layout[name] for layout in layouts])
            state[:, :2] = poses[:, :2]
            if name in _CUTLERY_HALF_DEPTH:
                half_yaw = (poses[:, 2] + math.pi / 2) / 2
                state[:, 3] = torch.cos(half_yaw)
                state[:, 6] = torch.sin(half_yaw)
            # Inactive objects rest on the room floor outside both camera views.
            state[poses[:, 0] > 8.0, 2] = 0.008 - OBJECT_BOUNDS[name][2]
            state[:, :3] += origins
            obj.write_root_pose_to_sim(state[:, :7], env_ids=env_ids)
            obj.write_root_velocity_to_sim(state[:, 7:13], env_ids=env_ids)


@configclass
class TablewareSortingSceneCfg(SingleArmFrankaTaskSceneCfg):
    scene = DINING_ROOM_CFG.replace(prim_path="{ENV_REGEX_NS}/Scene")
    rect_light = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Scene/RectLight")
    diningtable = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Scene/diningtable",
        init_state=AssetBaseCfg.InitialStateCfg(pos=DININGTABLE_WORLD_POS, rot=DININGTABLE_WORLD_ROT),
        spawn=sim_utils.UsdFileCfg(usd_path=DININGTABLE_USD, func=_spawn_diningtable),
    )
    green_basket = _basket("green_basket")
    white_basket = _basket("white_basket")
    red_basket = _basket("red_basket")
    bowl_1 = _tableware("bowl_1", "tableware_sorting/objects/Bowl/bowl.usda", (6.84, 3.07), 0.14)
    bowl_2 = _tableware(
        "bowl_2", "tableware_sorting/objects/Bowl/bowl.usda", (7.16, 2.92), 0.14, (0.24, 0.24, 0.24),
    )
    white_cup = _tableware("white_cup", "tableware_sorting/objects/Cup/cup.usda", (6.98, 3.07), 0.09, (0.94, 0.94, 0.94))
    orange_cup = _tableware("orange_cup", "tableware_sorting/objects/Cup/cup.usda", (6.82, 2.92), 0.09, (0.86, 0.27, 0.055))
    knife = _tableware("knife", "dining_room/objects/Knife/knife.usd", (6.98, 2.92), 0.06)
    fork = _tableware("fork", "dining_room/objects/Fork/fork.usd", (7.12, 3.07), 0.06)


@configclass
class TablewareSortingEventsCfg(SingleArmFrankaEventCfg):
    gripper_pad_material = EventTermCfg(
        func=randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="panda_.*finger"),
            "static_friction_range": (1.60, 1.60),
            "dynamic_friction_range": (1.40, 1.40),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 1,
        },
    )
    reset_tableware = EventTermCfg(func=RandomizeTableware, mode="reset")
    reset_light = randomize_light_conditions(
        "rect_light", intensity_range=(2500.0, 8000.0), color_variation=0.0, textures=[],
        color_temperature_range=(3000.0, 6500.0),
    )


@configclass
class TablewareSortingEnvCfg(SingleArmFrankaTaskEnvCfg):
    scene: TablewareSortingSceneCfg = TablewareSortingSceneCfg(env_spacing=15.0)
    observations: SingleArmFrankaObservationsCfg = SingleArmFrankaObservationsCfg()
    events: TablewareSortingEventsCfg = TablewareSortingEventsCfg()
    terminations: SingleArmFrankaTerminationsCfg = SingleArmFrankaTerminationsCfg()
    task_mode: str = "layout"
    record_tableware_signals: bool = True
    task_description: str = "Sort all tableware into their matching baskets."
    tracked_object_names: list[str] = list(OBJECT_CATEGORIES)
    fixed_object_names: list[str] = list(BASKET_POSITIONS)
    recorded_light_names: list[str] = ["rect_light"]
    object_references: dict = {
        "white_cup": {"name": "cups", "color": "white cup"},
        "orange_cup": {"name": "cups", "color": "orange cup"},
    }

    def __post_init__(self) -> None:
        super().__post_init__()
        self.sim.dt = 1.0 / 60.0
        self.decimation = 2
        self.sim.render_interval = self.decimation
        self.episode_length_s = 90
        self.dynamic_reset_gripper_effort_limit = False
        self.scene.robot.spawn.articulation_props.solver_velocity_iteration_count = 2
        self.scene.robot.actuators["panda_hand"].stiffness = 4000.0
        self.scene.robot.actuators["panda_hand"].effort_limit_sim = 55.0
        self.viewer.origin_type = "env"
        # Match the Entry camera calibration and the default GUI Perspective.
        self.viewer.eye = (7.05, 4.78, 1.16)
        self.viewer.lookat = (7.0, 2.9, 0.85)
        self.scene.front.offset.pos = FRONT_POSITION
        self.scene.front.offset.rot = FRONT_ROTATION
        self.scene.front.offset.convention = "opengl"
        self.scene.front.spawn.focal_length = 55
        self.scene.robot.init_state.pos = ROBOT_POSITION
        self.scene.robot.init_state.rot = (0.707, 0.0, 0.0, 0.707)
        self.scene.robot.init_state.joint_pos = {
            "panda_joint1": 0.0,
            "panda_joint2": -math.pi / 4,
            "panda_joint3": 0.0,
            "panda_joint4": -3 * math.pi / 4,
            "panda_joint5": 0.0,
            "panda_joint6": math.pi / 2,
            "panda_joint7": math.pi / 4,
            "panda_finger_joint1": 0.04,
            "panda_finger_joint2": 0.04,
        }

    def use_joint_position_actions(self) -> None:
        super().use_joint_position_actions()
        # A rim pinch does not need the full 80 mm aperture. Limit the sweep
        # over the neighbouring utensil when opening inside the basket.
        self.actions.gripper_action.open_command_expr = {"panda_finger_joint.*": TABLEWARE_GRIPPER_OPEN}

    def task_text(self, env, env_id: int = 0) -> str:
        plan = env.tableware_plans[env_id]
        return self.task_description if plan is None else plan.instruction
