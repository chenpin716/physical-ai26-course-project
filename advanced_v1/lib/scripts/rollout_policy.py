"""Shared LeRobot inference for batch rollout and interactive evaluation."""

import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.sensors import Camera
from lerobot.async_inference.helpers import raw_observation_to_observation
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from simulator import FRANKA_JOINT_NAMES

# Fields that newer LeRobot adds at training time but the inference-side
# LeRobot installed in the worker image doesn't accept. They're all
# training-only (LoRA, torch.compile, image-preproc) and safe to strip
# from the checkpoint's config.json before from_pretrained() reads it.
# Extend whenever draccus.utils.DecodingError surfaces a new field.
_LEROBOT_INCOMPAT_CONFIG_FIELDS: tuple[str, ...] = (
    "use_peft",
    "resize_shape",
    "crop_ratio",
    "compile_model",
    "compile_mode",
)


@contextmanager
def _compatible_checkpoint(checkpoint):
    """Load through a temporary config overlay when versions differ."""
    path = Path(checkpoint).resolve()
    cfg = path / "config.json"
    if not cfg.is_file():
        yield str(path)
        return
    config = json.loads(cfg.read_text())
    stripped = [name for name in _LEROBOT_INCOMPAT_CONFIG_FIELDS if name in config]
    if not stripped:
        yield str(path)
        return
    for name in stripped:
        del config[name]
    with TemporaryDirectory(prefix="lerobot-rollout-") as directory:
        overlay = Path(directory)
        for item in path.iterdir():
            if item != cfg:
                (overlay / item.name).symlink_to(item)
        (overlay / cfg.name).write_text(json.dumps(config))
        print(f"[rollout] omitted incompatible config fields for inference: {stripped}", flush=True)
        yield directory


def _shape_summary(value: Any) -> str:
    if isinstance(value, torch.Tensor):
        return f"Tensor(shape={tuple(value.shape)}, dtype={value.dtype}, device={value.device})"
    if isinstance(value, np.ndarray):
        return f"ndarray(shape={value.shape}, dtype={value.dtype})"
    return type(value).__name__


def _print_mapping_shapes(title: str, values: dict[str, Any]) -> None:
    print(title)
    for key in sorted(values):
        print(f"  {key}: {_shape_summary(values[key])}")


class LeRobotSyncPolicy:
    """Local LeRobot inference path matching the async server pipeline."""

    def __init__(
        self,
        policy_type: str,
        pretrained_name_or_path: str,
        camera_infos: dict[str, tuple[int, int]],
        actions_per_chunk: int | None,
        device: str,
        debug_policy_shapes: bool = False,
        independent_action_chunks: bool = False,
    ):
        self.device = device
        self._action_cache = None
        self.debug_policy_shapes = debug_policy_shapes
        self.state_joint_names = FRANKA_JOINT_NAMES
        self.action_dim = 8

        self.lerobot_features = self._build_lerobot_features(camera_infos)
        self.camera_keys = list(camera_infos.keys())

        print(
            f"Loading local LeRobot policy '{policy_type}' from {pretrained_name_or_path}...",
            flush=True,
        )
        # Strip training-only fields that newer LeRobot adds but the
        # inference-side LeRobot doesn't accept. Safe because these flags
        # never affect inference. See _patch_lerobot_config above.
        with _compatible_checkpoint(pretrained_name_or_path) as pretrained_name_or_path:
            policy_class = get_policy_class(policy_type)
            self.policy = policy_class.from_pretrained(pretrained_name_or_path, local_files_only=True)
            self.policy.to(device)
            self.policy.eval()
            if actions_per_chunk is not None:
                self._override_n_action_steps(actions_per_chunk)
            print(f"[SyncPolicy] {self._config_horizon_summary()}", flush=True)

            device_override = {"device": device}
            self.preprocessor, self.postprocessor = make_pre_post_processors(
                self.policy.config,
                pretrained_path=pretrained_name_or_path,
                preprocessor_overrides={
                    "device_processor": device_override,
                    "rename_observations_processor": {"rename_map": {}},
                },
                postprocessor_overrides={"device_processor": device_override},
            )
        if independent_action_chunks:
            from scripts.sadp.policy_action_cache import PolicyActionCache

            self._action_cache = PolicyActionCache(self.policy.config.n_action_steps)
        print("Local LeRobot policy is ready.", flush=True)

    def _override_n_action_steps(self, n_action_steps: int) -> None:
        """Replace n_action_steps of the loaded checkpoint, within the limits the policy supports."""
        config = self.policy.config
        if not hasattr(config, "n_action_steps"):
            raise ValueError(
                f"--policy_action_horizon is not supported by '{config.type}': its config has no n_action_steps."
            )
        if n_action_steps <= 0:
            raise ValueError(f"--policy_action_horizon must be positive, got {n_action_steps}.")
        if getattr(config, "temporal_ensemble_coeff", None) is not None and n_action_steps != 1:
            raise ValueError("--policy_action_horizon must be 1 for ACT with temporal ensembling.")
        if hasattr(config, "horizon") and hasattr(config, "n_obs_steps"):
            # Diffusion Policy keeps actions[n_obs_steps - 1 : n_obs_steps - 1 + n_action_steps] of the horizon.
            max_steps = config.horizon - config.n_obs_steps + 1
        else:
            max_steps = getattr(config, "chunk_size", None)
        if max_steps is not None and n_action_steps > max_steps:
            raise ValueError(
                f"--policy_action_horizon={n_action_steps} exceeds the {max_steps} actions that one inference of"
                f" this checkpoint predicts."
            )
        print(
            f"[SyncPolicy] n_action_steps: checkpoint {config.n_action_steps} -> override {n_action_steps}",
            flush=True,
        )
        config.n_action_steps = n_action_steps
        # The action queues are sized from n_action_steps, so rebuild them.
        self.reset()

    def reset(self, env_ids: list[int] | None = None):
        if self._action_cache is not None:
            self._action_cache.reset(env_ids)
            if env_ids is not None:
                return
        policy_reset = getattr(self.policy, "reset", None)
        if callable(policy_reset):
            policy_reset()

    def _build_lerobot_features(
        self, camera_infos: dict[str, tuple[int, int]]
    ) -> dict[str, dict]:
        features = {
            "observation.state": {
                "dtype": "float32",
                "shape": (len(self.state_joint_names),),
                "names": [f"{joint_name}.pos" for joint_name in self.state_joint_names],
            }
        }
        for camera_key, camera_image_shape in camera_infos.items():
            features[f"observation.images.{camera_key}"] = {
                "dtype": "image",
                "shape": (camera_image_shape[0], camera_image_shape[1], 3),
                "names": ["height", "width", "channels"],
            }
        return features

    def _build_raw_observation(
        self, observation_dict: dict, env_index: int
    ) -> dict[str, Any]:
        raw_observation = {
            key: observation_dict[key].cpu().numpy().astype(np.uint8)[env_index]
            for key in self.camera_keys
        }
        task = observation_dict["task_description"]
        # One text for every env, or one per env (the colors named in the text differ between envs).
        raw_observation["task"] = task[env_index] if isinstance(task, list) else task

        joint_pos = observation_dict["joint_pos"].cpu().numpy()

        for joint_index, joint_name in enumerate(self.state_joint_names):
            raw_observation[f"{joint_name}.pos"] = joint_pos[env_index, joint_index].item()

        return raw_observation

    def _collate_observations(self, obs_list: list[dict[str, Any]]) -> dict[str, Any]:
        """Stack per-env prepared observations into a single batched observation.

        Each entry in ``obs_list`` carries a leading batch dim of 1 (one env),
        so tensors concatenate along dim 0 into a (num_envs, ...) batch that the
        policy's ``select_action`` consumes in one call — keeping its internal
        action/observation queues batch-consistent across envs.
        """
        if len(obs_list) == 1:
            return obs_list[0]
        collated: dict[str, Any] = {}
        for key in obs_list[0]:
            values = [obs[key] for obs in obs_list]
            first = values[0]
            if isinstance(first, torch.Tensor):
                collated[key] = torch.cat(values, dim=0)
            elif isinstance(first, list):
                collated[key] = [item for value in values for item in value]
            else:
                collated[key] = values
        return collated

    def _config_horizon_summary(self) -> str:
        names = ["chunk_size", "n_action_steps", "action_chunk_size", "action_horizon"]
        values = []
        for name in names:
            if hasattr(self.policy.config, name):
                values.append(f"{name}={getattr(self.policy.config, name)}")
        return ", ".join(values) if values else "no known horizon fields found"

    def _prepare_observation(self, raw_observation: dict[str, Any]) -> dict[str, Any]:
        observation = raw_observation_to_observation(
            raw_observation,
            self.lerobot_features,
            self.policy.config.image_features,
        )
        if self.debug_policy_shapes:
            _print_mapping_shapes("[SyncPolicy] Prepared observation:", observation)

        observation = self.preprocessor(observation)
        if self.debug_policy_shapes:
            _print_mapping_shapes("[SyncPolicy] Preprocessed observation:", observation)
        return observation

    def _predict_lerobot_actions(self, observation: dict[str, Any]) -> torch.Tensor:
        with torch.inference_mode():
            action = self.policy.select_action(observation)
        return self.postprocessor(action)

    def _convert_actions_to_leisaac(self, action_tensor: torch.Tensor) -> np.ndarray:
        actions = action_tensor.to("cpu").numpy()
        if actions.shape[-1] != self.action_dim:
            raise ValueError(f"Expected {self.action_dim} action values, got {actions.shape[-1]}.")
        return actions

    def _prepare_batch(self, observation_dict: dict, env_ids) -> dict:
        obs_batch = []
        for env_index in env_ids:
            raw_observation = self._build_raw_observation(observation_dict, env_index)
            if self.debug_policy_shapes and env_index == 0:
                _print_mapping_shapes("[SyncPolicy] Raw observation (env 0):", raw_observation)
            obs_batch.append(self._prepare_observation(raw_observation))

        return self._collate_observations(obs_batch)

    def get_action(self, observation_dict: dict, horizons: list[int] | None = None) -> torch.Tensor:
        num_envs = observation_dict["joint_pos"].shape[0]
        if self._action_cache is None:
            observation = self._prepare_batch(observation_dict, range(num_envs))
            action_tensor = self._predict_lerobot_actions(observation)
        else:
            def predict(env_ids):
                observation = self._prepare_batch(observation_dict, env_ids)
                return self.policy.predict_action_chunk(observation)

            with torch.inference_mode():
                action_tensor = self.postprocessor(self._action_cache.next_action(num_envs, predict, horizons))
        actions = self._convert_actions_to_leisaac(action_tensor)
        # actions: (num_envs, action_dim) — one action per env for this step.
        return torch.from_numpy(actions)


def preprocess_obs_dict(obs_dict: dict, language_instruction: str):
    obs_dict["task_description"] = language_instruction
    return obs_dict


def get_policy_type(policy_type_arg: str) -> str:
    if not policy_type_arg.startswith("lerobot-"):
        raise ValueError(
            f"rollout.py only supports local LeRobot policies, got '{policy_type_arg}'. "
            "Use --policy_type=lerobot-<type>."
        )
    return policy_type_arg.split("lerobot-", 1)[1]


def get_camera_infos(
    env: ManagerBasedRLEnv, policy_obs_dict: dict
) -> dict[str, tuple[int, int]]:
    camera_infos = {}
    for key, sensor in env.scene.sensors.items():
        if isinstance(sensor, Camera) and key in policy_obs_dict:
            camera_infos[key] = sensor.image_shape
    return camera_infos


