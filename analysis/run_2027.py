#!/usr/bin/env python3
"""Calendar-2027 incidence on projected caps.

The domestic leg is the observed January-March 2027 cap followed by published
forecasts for April-December 2027 (``observed.CAP_FORECAST_SETS``), against the
April-June 2026 cap held flat. The pump leg holds the latest observed
duty-netted pump price through 2027. Households and incomes are PolicyEngine
UK's 2026 (fiscal 2026-27) model year, at pre-war prices, as in the main runs.

Writes ``results/projected_2027{,_low,_flat}/``: ``shock.json``, one JSON per
policy, ``enacted_package.json``, ``aggregates.json``, ``income_concepts.json``
and ``equal_cost.json``, which rescales every alternative to the enacted
package's cost. The last file is also written for the observed window, to
``results/realised_2026/``.
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np
from run_incidence import RESULTS, _asdict, _load_env, dataset_path

from uk_iran_conflict import observed as obs
from uk_iran_conflict import policies as pol
from uk_iran_conflict import scenarios as scen
from uk_iran_conflict.incidence import (
    ahc_deciles,
    load_baseline,
    pct_of_income,
    run_scenario,
    wmean,
    wsum,
)

MONTHS = scen.months_between("2027-01", "2027-12")
RUNS = (
    ("central", "projected_2027"),
    ("low", "projected_2027_low"),
    ("flat", "projected_2027_flat"),
)


def window_2027(name: str) -> scen.Scenario:
    """The observed-price central scenario moved onto calendar 2027.

    :func:`scenarios.on_window` also rebuilds the structural phase-in profile,
    which has no wholesale profile for late 2027 and is not read on observed
    prices; the window-dependent fields read on observed prices are set here.
    """
    s = scen.SCENARIOS["realised_2026"]
    quarters = scen.quarters_of(MONTHS)
    return dataclasses.replace(
        s,
        key=name,
        quarter_labels=quarters,
        window_months=MONTHS,
        pass_through=dataclasses.replace(
            s.pass_through,
            phase_in_profile=tuple(1.0 for _ in quarters),
            consumption_weights_gas=scen.quarterly_consumption_weights(
                MONTHS, scen.MONTHLY_CONSUMPTION_WEIGHTS_GAS
            ),
            consumption_weights_electricity=scen.quarterly_consumption_weights(
                MONTHS, scen.MONTHLY_CONSUMPTION_WEIGHTS_ELECTRICITY
            ),
        ),
    )


def equal_cost(base, cost, mt) -> dict:
    """Every instrument rescaled to cost what the enacted package costs.

    Offset per pound falls as an instrument grows, because more households are
    paid more than they lost, so instruments of different size cannot be ranked
    on it. An instrument that cannot reach the common cost inside its own
    parameter range is stopped at its ceiling and marked ``reaches_envelope``
    false (the full VAT cut, on the observed window).
    """
    envelope = wsum(pol.ENACTED_PACKAGE.gain(base, cost, mt), base.weight) / 1e9
    bottom3 = (base.decile >= 1) & (base.decile <= 3)
    w, loss = base.weight, cost.total
    out = {"envelope_bn": float(envelope), "policies": {}}
    for policy in (pol.ENACTED_PACKAGE, *pol.POLICIES.values()):
        score, gain = pol.score_policy_at_envelope(base, cost, mt, policy, envelope)
        row = _asdict(score)
        row["reaches_envelope"] = bool(abs(score.cost_bn - envelope) <= 1e-6 * envelope)
        row["bottom_three_loss_offset"] = float(
            wsum(np.minimum(gain, loss)[bottom3], w[bottom3])
            / wsum(loss[bottom3], w[bottom3])
        )
        out["policies"][policy.key] = row
    return out


def income_concepts(base, cost) -> dict:
    """Decile-one to decile-ten ratio with income before housing costs.

    ``ahc_ranked`` changes only the denominator; ``bhc_ranked`` ranks households
    on that income as well, as published disposable-income deciles do.
    """
    income = base.equiv_income_bhc
    out = {}
    for name, decile in (
        ("ahc_ranked", base.decile),
        ("bhc_ranked", ahc_deciles(income, base.weight, base.people)),
    ):
        one, ten = (
            float(
                pct_of_income(
                    cost.total[decile == d],
                    income[decile == d],
                    base.weight[decile == d],
                )
            )
            for d in (1, 10)
        )
        out[name] = {"decile1_pct": one, "decile10_pct": ten, "ratio": one / ten}
    return out


def main() -> None:
    _load_env()
    path = dataset_path()
    base = load_baseline(path, 2026)
    mt = pol.means_tested_flag(path, 2026)
    base = dataclasses.replace(base, means_tested=mt)
    pol.ACTIVE_WINDOW_MONTHS = MONTHS
    for forecast, name in RUNS:
        obs.use_cap_forecasts(forecast)
        scenario = window_2027(name)
        result, cost = run_scenario(base, scenario)
        out = RESULTS / name
        out.mkdir(parents=True, exist_ok=True)
        payload = _asdict(result)
        payload["means_tested_share"] = float(wmean(mt.astype(float), base.weight))
        payload["modelled_window"] = "January 2027 - December 2027"
        payload["cap_forecasts"] = {
            q: {"typical_bill_gbp": v[0], "electricity_vat": v[1], "source": v[2]}
            for q, v in obs.CAP_FORECASTS.items()
        }
        payload["annual_gas_change"] = scenario.annual_retail_shock.gas_pct_change
        payload["annual_electricity_change"] = (
            scenario.annual_retail_shock.electricity_pct_change
        )
        payload["pump_changes"] = list(scenario.sustained_pump_changes)
        (out / "shock.json").write_text(json.dumps(payload, indent=2))
        print(
            f"{name}: £{result.aggregate_cost_bn:.1f}bn, mean "
            f"£{result.mean_loss_gbp:.0f} ({result.mean_loss_pct:.2f}%), D1 "
            f"{result.decile[0].mean_loss_pct:.2f}% D10 "
            f"{result.decile[-1].mean_loss_pct:.2f}%, fuel share "
            f"{result.motor_fuel_share_of_loss:.3f}"
        )
        for pkey, policy in pol.POLICIES.items():
            score, _ = pol.score_policy(base, cost, mt, policy)
            (out / f"{pkey}.json").write_text(json.dumps(_asdict(score), indent=2))
        enacted, _ = pol.score_policy(base, cost, mt, pol.ENACTED_PACKAGE)
        ep = _asdict(enacted)
        hep = base.energy_payment
        ep["household_energy_payment_bn"] = float(wsum(hep, base.weight) / 1e9)
        ep["household_energy_payment_recipients_m"] = float(
            base.weight[hep > 0].sum() / 1e6
        )
        vat = pol.enacted_electricity_vat_relief(base, cost)
        ep["electricity_vat_relief_bn"] = float(wsum(vat, base.weight) / 1e9)
        (out / "enacted_package.json").write_text(json.dumps(ep, indent=2))
        (out / "income_concepts.json").write_text(
            json.dumps(income_concepts(base, cost), indent=2)
        )
        (out / "equal_cost.json").write_text(
            json.dumps(equal_cost(base, cost, mt), indent=2)
        )
        (out / "aggregates.json").write_text(
            json.dumps(
                {
                    "aggregate_energy_spend_bn": wsum(base.energy, base.weight) / 1e9,
                    "aggregate_fuel_spend_bn": wsum(base.motor_fuel, base.weight) / 1e9,
                },
                indent=2,
            )
        )
    obs.use_cap_forecasts(None)
    pol.ACTIVE_WINDOW_MONTHS = None
    _, cost = run_scenario(base, scen.SCENARIOS["realised_2026"])
    (RESULTS / "realised_2026" / "equal_cost.json").write_text(
        json.dumps(equal_cost(base, cost, mt), indent=2)
    )


if __name__ == "__main__":
    main()
