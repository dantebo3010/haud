"""Seeds for the haud experiments, fixed before any result was produced.

The warehouse tasks are generated from a seed exactly as in rus. The rus
benchmark reserves seeds 0-2999 for its own splits (development 0-999,
sealed benchmark 1000-1029, reserved 1030-1999, selection 2000-2999), so
haud uses fresh ranges above them:

========== ============ ==================================================
split      seeds        use
========== ============ ==================================================
DEV        0-999        prompt development, tests, debugging (shared with
                        rus's development split; never reported)
LLM        3000-3099    sealed: the LLM-planner experiment only
RL         4000-4049    sealed: the RL experiment's training seeds only
========== ============ ==================================================

The experiment scripts take their seeds from these ranges and record them
in every receipt.
"""

DEV = range(0, 1000)
LLM = range(3000, 3100)
RL = range(4000, 4050)
SEALED = (LLM, RL)


def is_sealed(seed: int) -> bool:
    return any(int(seed) in r for r in SEALED)
