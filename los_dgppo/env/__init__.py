"""Environment factory for LOS-DGPPO benchmark scenarios (Paper Sec. V-A)."""

import numpy as np
from .los_lidar_env import EnvConfig, EnvState, LosLidarEnv


SCENARIO_DEFAULTS = {
    "RandomClutter": dict(area_size=2.0, n_obs=8, max_steps=200),
    "NarrowDoorway": dict(area_size=2.2, n_obs=0, max_steps=260),
    "LCorridor": dict(area_size=2.1, n_obs=0, max_steps=260),
    "ScaleUp": dict(area_size=2.0, n_obs=8, max_steps=240),
}


def make_env(scenario: str = "RandomClutter", num_agents: int = 4, **overrides) -> LosLidarEnv:
    if scenario not in SCENARIO_DEFAULTS:
        raise ValueError(f"Unknown scenario {scenario!r}; choose from {list(SCENARIO_DEFAULTS)}")
    params = dict(SCENARIO_DEFAULTS[scenario])
    if scenario == "ScaleUp" or (num_agents > 4 and "area_size" not in overrides):
        # Keep robot & obstacle spatial density constant as N scales (4 -> 16, 32, 64, 128)
        scale = float(np.sqrt(num_agents / 4.0))
        params["area_size"] = round(2.0 * scale, 3)
        if scenario in ("RandomClutter", "ScaleUp") and "n_obs" not in overrides:
            params["n_obs"] = int(round(6.0 * (num_agents / 4.0)))
        if "max_steps" not in overrides:
            params["max_steps"] = int(round(200 * (0.35 + 0.65 * scale)))
    params.update(scenario=scenario, num_agents=num_agents)
    params.update({k: v for k, v in overrides.items() if v is not None})
    return LosLidarEnv(EnvConfig(**params))
