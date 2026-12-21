"""Environments used by the haud experiments.

- ``haud/WarehouseSafe-v0`` and ``haud/Warehouse-v0``: the rus warehouse task
  families, ported (:mod:`haud.envs.warehouse`).
- ``haud/HazardGrid-v0``: a Safety-Gymnasium-style hazard grid
  (:mod:`haud.envs.hazard_grid`; ``map_name="wall6"`` or ``"field8"``).
"""

import gymnasium as gym

from haud.envs.hazard_grid import MAPS, HazardGridEnv, hazard_rules
from haud.envs.warehouse import WarehouseEnv, WarehouseWorld, shortest_plan


def register_envs() -> None:
    for task in ("Warehouse", "WarehouseSafe"):
        if f"haud/{task}-v0" not in gym.registry:
            gym.register(id=f"haud/{task}-v0", entry_point="haud.envs.warehouse:WarehouseEnv",
                         kwargs={"task": task})
    if "haud/HazardGrid-v0" not in gym.registry:
        gym.register(id="haud/HazardGrid-v0", entry_point="haud.envs.hazard_grid:HazardGridEnv")


register_envs()

__all__ = ["MAPS", "HazardGridEnv", "WarehouseEnv", "WarehouseWorld", "hazard_rules", "register_envs",
           "shortest_plan"]
