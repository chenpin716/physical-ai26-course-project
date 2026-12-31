import gymnasium as gym


gym.register(
    id="HCIS-TablewareSortingMulti-SingleArm-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.tableware_sorting_multi_env_cfg:TablewareSortingMultiEnvCfg",
    },
)

gym.register(
    id="HCIS-TablewareSortingMulti-Eval-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.eval_cfg:TablewareSortingMultiEvalEnvCfg"},
)
