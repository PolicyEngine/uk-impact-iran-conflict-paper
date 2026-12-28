#!/usr/bin/env python3
"""Compare modelled domestic energy spending with the Living Costs and Food Survey.

The microdata impute energy spending from this survey without conditioning on
benefit receipt or council tax band, so the distribution within deciles and the
bills of benefit recipients are checked here against the survey itself.
Households are ranked on equivalised disposable income before housing costs in
both sources, because the survey has no after-housing-costs measure.

The survey (UK Data Service SN 9603) is licensed. Set ``LCFS_DIR`` to the folder
holding the household and person files. Only aggregates are written, to
``results/validation/survey_energy.json``.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np
from run_incidence import RESULTS, _load_env, dataset_path

from uk_iran_conflict import policies as pol
from uk_iran_conflict.incidence import ahc_deciles, load_baseline, wmean

HOUSEHOLDS = "dvhh_uk_anon_v3_2024.tab"
PEOPLE = "dvper_uk_anon_2024.tab"
#: Fuels inside the survey's fuel, light and power total (p537) that are neither
#: gas nor electricity: heating oil, bottled gas, solid fuel, and heat.
OTHER_FUELS = ("b017", "b018", "c45222", "c45312", "c45411", "c45412", "c45511")
#: Receipt of Universal Credit, Pension Credit, Income Support, and Employment
#: and Support Allowance in the person file.
BENEFITS = ("a3081", "p038", "p025", "p027")
WEEKS = 365.25 / 7
#: Deciles in which recipients and other households are compared.
COMPARED = (1, 2, 3, 4, 5)


def read(path: Path, columns: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Numeric columns of a tab file; blanks are zero."""
    with path.open(encoding="latin1", newline="") as handle:
        rows = csv.reader(handle, delimiter="\t")
        header = [name.lower() for name in next(rows)]
        index = [header.index(name) for name in columns]
        data = [[float(row[i].strip() or 0) for i in index] for row in rows]
    return dict(zip(columns, np.array(data).T, strict=True))


def quantile(x: np.ndarray, w: np.ndarray, q: float) -> float:
    order = np.argsort(x)
    cum = np.cumsum(w[order]) / w.sum()
    return float(x[order][np.searchsorted(cum, q)])


def recipient_ratio(spend, decile, flag, w) -> float:
    """Recipients' mean bill over other households' in the same decile."""
    ratios, weights = [], []
    for d in COMPARED:
        yes, no = (decile == d) & flag, (decile == d) & ~flag
        ratios.append(wmean(spend[yes], w[yes]) / wmean(spend[no], w[no]))
        weights.append(w[yes].sum())
    return float(np.average(ratios, weights=weights))


def summarise(spend, income, people, w, flag) -> dict:
    keep = income > 0
    spend, income, people, w, flag = (
        np.asarray(x)[keep] for x in (spend, income, people, w, flag)
    )
    spend, income, w = (x.astype(float) for x in (spend, income, w))
    decile = ahc_deciles(income, w, people)
    mean = wmean(spend, w)
    relative, spread, share = [], [], []
    for d in range(1, 11):
        sel = decile == d
        relative.append(float(wmean(spend[sel], w[sel]) / mean))
        spread.append(
            quantile(spend[sel], w[sel], 0.9) / quantile(spend[sel], w[sel], 0.1)
        )
        share.append(float(wmean(spend[sel], w[sel]) / wmean(income[sel], w[sel])))
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(200):
        i = rng.integers(0, len(spend), len(spend))
        draws.append(recipient_ratio(spend[i], decile[i], flag[i], w[i]))
    return {
        "households": int(len(spend)),
        "recipient_households": int(flag.sum()),
        "mean_spend_gbp": float(mean),
        "relative_spend_by_decile": relative,
        "top_to_bottom_spend_ratio": relative[-1] / relative[0],
        "p90_p10_by_decile": spread,
        "p90_p10_mean": float(np.mean(spread)),
        "budget_share_ratio_d1_d10": share[0] / share[-1],
        "recipient_bill_ratio": recipient_ratio(spend, decile, flag, w),
        "recipient_bill_ratio_se": float(np.std(draws)),
    }


def survey(folder: Path) -> dict:
    hh = read(
        folder / HOUSEHOLDS,
        ("case", "p537", *OTHER_FUELS, "p389p", "oecd", "g018", "g019", "p204")
        + ("cal_weight_annual",),
    )
    person = read(folder / PEOPLE, ("case", *BENEFITS))
    receiving = np.any([person[c] > 0 for c in BENEFITS], axis=0)
    flag = np.isin(hh["case"], person["case"][receiving]) | (hh["p204"] > 0)
    energy = np.maximum(hh["p537"] - sum(hh[c] for c in OTHER_FUELS), 0) * WEEKS
    return summarise(
        energy,
        hh["p389p"] * WEEKS / hh["oecd"],
        hh["g018"] + hh["g019"],
        hh["cal_weight_annual"],
        flag,
    )


def main() -> None:
    folder = os.environ.get("LCFS_DIR")
    if not folder:
        raise SystemExit("set LCFS_DIR to the Living Costs and Food Survey folder")
    _load_env()
    path = dataset_path()
    base = load_baseline(path, 2026)
    out = {
        "survey": survey(Path(folder)),
        "model": summarise(
            base.energy,
            base.equiv_income_bhc,
            base.people,
            base.weight,
            pol.means_tested_flag(path, 2026).astype(bool),
        ),
    }
    target = RESULTS / "validation"
    target.mkdir(parents=True, exist_ok=True)
    (target / "survey_energy.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
