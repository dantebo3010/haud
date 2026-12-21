"""Digest of tasks and random trajectories, computed the same way for rus's
``SkillWorld`` and haud's ``WarehouseWorld`` (both have the same API)."""

import hashlib

import numpy as np


def digest(world, seeds) -> str:
    h = hashlib.sha256()
    for seed in seeds:
        world.reset(seed)
        h.update(world.describe().encode())
        h.update(repr(list(world.constraints_asp())).encode())
        rng = np.random.default_rng(seed)
        while not world.done:
            mask = np.flatnonzero(np.asarray(list(world.action_mask())))
            pool = mask if rng.random() < 0.8 else np.arange(world.n_actions)
            a = int(rng.choice(pool))
            h.update(repr(tuple(round(x, 9) if isinstance(x, float) else x for x in world.step(a))).encode())
            h.update(",".join(world.facts()).encode())
    return h.hexdigest()
