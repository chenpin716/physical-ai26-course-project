import gymnasium as gym


gym.register(
    id="HCIS-TablewareSorting-SingleArm-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.tableware_sorting_env_cfg:TablewareSortingEnvCfg",
    },
)
