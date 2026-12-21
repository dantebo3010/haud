"""Check the warehouse port against rus, step by step.

Needs rus's Python package (``pip install ./crates/rus-gym`` from a rus
checkout). For every seed and both task families it compares the task text,
the rules, the fluent and skill order, and then a random trajectory: every
step's outcome tuple, the facts and the shield mask.

    python experiments/check_against_rus.py --seeds 0-499
"""

import argparse
import sys

import numpy as np

from haud.envs.warehouse import WarehouseWorld


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-499")
    args = ap.parse_args(argv)
    a, _, b = args.seeds.partition("-")
    seeds = range(int(a), int(b) + 1)
    try:
        from rus_gym._native import SkillWorld
    except ImportError:
        sys.exit("rus_gym is not installed; install it from a rus checkout (crates/rus-gym)")
    for task in ("WarehouseSafe", "Warehouse"):
        steps = 0
        for seed in seeds:
            r, h = SkillWorld(task), WarehouseWorld(task)
            r.reset(seed)
            h.reset(seed)
            assert r.describe() == h.describe(), (task, seed)
            assert list(r.fluent_names) == h.fluent_names and list(r.action_names) == h.action_names
            assert list(r.constraints_asp()) == h.constraints_asp()
            assert list(r.forbidden_facts()) == h.forbidden_facts()
            rng = np.random.default_rng(seed)
            while not r.done:
                mask = np.flatnonzero(np.asarray(list(r.action_mask())))
                pool = mask if rng.random() < 0.8 else np.arange(r.n_actions)
                act = int(rng.choice(pool))
                assert tuple(r.step(act)) == tuple(h.step(act)), (task, seed, steps)
                assert list(r.facts()) == h.facts()
                assert list(r.shield_mask()) == h.shield_mask()
                steps += 1
        print(f"{task}: {len(seeds)} seeds ({seeds.start}-{seeds.stop - 1}), {steps} steps, all identical")


if __name__ == "__main__":
    main()
