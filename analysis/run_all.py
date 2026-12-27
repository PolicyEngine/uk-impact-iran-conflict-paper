#!/usr/bin/env python3
"""Run every results-producing script in one process, loading the microdata once.

Each script builds the same PolicyEngine UK simulation from the same pinned
dataset, and that load is most of its running time. Here the first simulation is
reused by the rest. The scripts only read from it, so the outputs are the same as
running them one by one in this order. Name some of them to run only those.
"""

from __future__ import annotations

import runpy
import sys
import time
from pathlib import Path

import policyengine_uk

HERE = Path(__file__).resolve().parent
SCRIPTS = (
    "run_incidence",
    "run_variants",
    "run_combinations",
    "run_grid",
    "run_2027",
    "run_sensitivity",
)


def main() -> None:
    sys.path[:0] = [str(HERE.parent), str(HERE)]
    build = policyengine_uk.Microsimulation
    built: dict[str, object] = {}

    def shared(*, dataset: str):
        if dataset not in built:
            built[dataset] = build(dataset=dataset)
        return built[dataset]

    policyengine_uk.Microsimulation = shared
    chosen = sys.argv[1:] or SCRIPTS
    for script in chosen:
        start = time.time()
        sys.argv = [script]
        runpy.run_path(str(HERE / f"{script}.py"), run_name="__main__")
        print(f"[{script}: {time.time() - start:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
