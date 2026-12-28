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
    apply_calibration,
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
    false (the full VAT cut, whose cost falls just short of the package's).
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


def tariff_context(base, cost, mt) -> dict:
    """Where the 35 per cent tariff's support goes, beside a flat payment.

    The flat rebate is rescaled to the tariff's own cost, so that the two differ
    in who is paid and in what form, not in size.
    """
    w, loss = base.weight, cost.total
    bottom3 = (base.decile >= 1) & (base.decile <= 3)
    tariff = pol.POLICIES["social_tariff"].gain(base, cost, mt)
    rebate = pol.POLICIES["ippr_rebate"].gain(base, cost, mt)
    rebate = rebate * wsum(tariff, w) / wsum(rebate, w)

    def offset(gain, group) -> float:
        kept = np.minimum(gain, loss)[group]
        return float(wsum(kept, w[group]) / wsum(loss[group], w[group]))

    everyone = np.ones(base.n, dtype=bool)
    return {
        "cost_bn": float(wsum(tariff, w) / 1e9),
        "excess_bn": float(wsum(np.clip(tariff - loss, 0, None), w) / 1e9),
        "eligible_share_of_loss": float(wsum(loss[mt], w[mt]) / wsum(loss, w)),
        "eligible_loss_offset": offset(tariff, mt),
        "tariff_offset": offset(tariff, everyone),
        "tariff_bottom_three_offset": offset(tariff, bottom3),
        "rebate_at_tariff_cost_offset": offset(rebate, everyone),
        "rebate_at_tariff_cost_bottom_three_offset": offset(rebate, bottom3),
    }


def price_checks(base) -> dict:
    """Calendar 2027 with the October 2026 pump peak held for the year.

    Everything else is the central path, so the difference from it is the
    contribution of the pump-price assumption.
    """
    s = window_2027("projected_2027_peak_fuel")
    peak = scen.SCENARIOS["realised_2026_peak_fuel"].sustained_pump_changes
    changes = s.sustained_pump_changes
    fuel_now = base.petrol * changes[0] + base.diesel * changes[1]
    fuel_peak = base.petrol * peak[0] + base.diesel * peak[1]
    _, cost = run_scenario(base, s)
    total = cost.gas + cost.electricity + fuel_peak
    w = base.weight
    if not np.isclose(wsum(fuel_now, w), wsum(cost.motor_fuel, w)):
        raise AssertionError("motor-fuel leg does not reproduce the central path")
    income = base.equiv_income_ahc

    def burden(d: int) -> float:
        sel = base.decile == d
        return float(pct_of_income(total[sel], income[sel], w[sel]))

    # March to August 2026, the six months of the Energy and Climate
    # Intelligence Unit's motor-fuel estimate, each month weighted equally.
    months = tuple(f"2026-{m:02d}" for m in range(3, 9))
    petrol0, diesel0, _ = obs.PUMP_MONTHLY_P_PER_LITRE[obs.PUMP_BASE_MONTH]
    petrol_up, diesel_up = (
        np.mean([obs.PUMP_MONTHLY_P_PER_LITRE[m][i] for m in months]) / start - 1
        for i, start in enumerate((petrol0, diesel0))
    )
    six_months = (base.petrol * petrol_up + base.diesel * diesel_up) / 2

    order = np.argsort(cost.total)
    cum = np.cumsum(w[order]) / w.sum()
    median = cost.total[order][np.searchsorted(cum, 0.5)]

    return {
        "median_loss_gbp": float(median),
        "six_month_fuel_bn": float(wsum(six_months, w) / 1e9),
        "six_month_fuel_mean_gbp": float(wmean(six_months, w)),
        "peak_fuel_aggregate_bn": float(wsum(total, w) / 1e9),
        "peak_fuel_mean_gbp": float(wmean(total, w)),
        "peak_fuel_motor_fuel_share": float(wsum(fuel_peak, w) / wsum(total, w)),
        "peak_fuel_ratio": burden(1) / burden(10),
    }


#: Share of households on fixed tariffs, about 10 of 30 million (Ofgem, 25
#: November 2026).
FIXED_SHARE = 1 / 3


def fixed_tariff_check(base, cost) -> dict:
    """The 2027 loss if fixed tariffs shielded a third of households all year.

    No published source gives fixed tariffs by income, so two illustrations are
    run on expected losses: the same share in every decile, and the whole third
    in the top half of the distribution.
    """
    w, income = base.weight, base.equiv_income_ahc
    top = base.decile > 5
    top_share = w[top].sum() / w.sum()
    out = {}
    for name, shielded in (
        ("even", np.full(base.n, FIXED_SHARE)),
        ("top_half", np.where(top, FIXED_SHARE / top_share, 0.0)),
    ):
        loss = cost.motor_fuel + cost.domestic * (1 - shielded)
        one, ten = (
            float(
                pct_of_income(
                    loss[base.decile == d],
                    income[base.decile == d],
                    w[base.decile == d],
                )
            )
            for d in (1, 10)
        )
        out[name] = {
            "mean_gbp": float(wmean(loss, w)),
            "aggregate_bn": float(wsum(loss, w) / 1e9),
            "decile1_pct": one,
            "decile10_pct": ten,
            "ratio": one / ten,
        }
    return out


def rescaled_spending(base, scenario) -> dict:
    """The 2027 results on spending rescaled to ONS Family Spending."""
    out = {}
    for name in ("ons_fuel_shape", "ons_both_levels"):
        result, _ = run_scenario(apply_calibration(base, name), scenario)
        one, ten = result.decile[0].mean_loss_pct, result.decile[-1].mean_loss_pct
        out[name] = {
            "mean_gbp": result.mean_loss_gbp,
            "aggregate_bn": result.aggregate_cost_bn,
            "decile1_pct": one,
            "decile10_pct": ten,
            "ratio": one / ten,
        }
    return out


def survey_profile(base, scenario, mt) -> dict:
    """The 2027 results if gas and electricity followed the survey's profile.

    Each household's domestic spending is scaled so that mean spending by decile
    of income before housing costs has the relative profile of the Living Costs
    and Food Survey (``validate_survey.py``); the national total is unchanged.
    """
    check = json.loads((RESULTS / "validation" / "survey_energy.json").read_text())
    ranked = ahc_deciles(base.equiv_income_bhc, base.weight, base.people)
    factor = np.ones(base.n)
    for d in range(1, 11):
        factor[ranked == d] = (
            check["survey"]["relative_spend_by_decile"][d - 1]
            / check["model"]["relative_spend_by_decile"][d - 1]
        )
    factor *= wsum(base.energy, base.weight) / wsum(base.energy * factor, base.weight)
    scaled = dataclasses.replace(
        base, gas=base.gas * factor, electricity=base.electricity * factor
    )
    result, cost = run_scenario(scaled, scenario)
    one, ten = result.decile[0], result.decile[-1]
    common = equal_cost(scaled, cost, mt)["policies"]
    return {
        "mean_gbp": result.mean_loss_gbp,
        "mean_gbp_by_decile": [row.mean_loss_gbp for row in result.decile],
        "decile1_pct": one.mean_loss_pct,
        "decile10_pct": ten.mean_loss_pct,
        "ratio": one.mean_loss_pct / ten.mean_loss_pct,
        "bottom_three_offset": {
            key: common[key]["bottom_three_loss_offset"]
            for key in ("enacted_package", "social_tariff", "ippr_rebate")
        },
    }


def duty_check(base, cost, mt) -> dict:
    """The enacted package with the cancelled fuel-duty steps counted as relief.

    The shock is measured net of duty, so the loss is unchanged and the steps
    cancelled after the conflict began enter as a gain, as the VAT relief does.
    """
    petrol0, diesel0, _ = obs.PUMP_MONTHLY_P_PER_LITRE[obs.PUMP_BASE_MONTH]
    litres = 100.0 * (base.petrol / petrol0 + base.diesel / diesel0)
    duty = litres * obs.duty_relief_p_per_litre() / 100.0
    package = pol.ENACTED_PACKAGE.gain(base, cost, mt)
    w, loss = base.weight, cost.total
    bottom3 = (base.decile >= 1) & (base.decile <= 3)
    ranked = (base.decile >= 1) & (base.decile <= 10)
    both = np.minimum(package + duty, loss)
    score, _ = pol.score_policy(
        base, cost, mt, pol.ENACTED_PACKAGE, gain=package + duty
    )
    return {
        "relief_p_per_litre": obs.duty_relief_p_per_litre(),
        "duty_relief_bn": float(wsum(duty, w) / 1e9),
        "duty_share_to_bottom_three": float(
            wsum(duty[bottom3], w[bottom3]) / wsum(duty[ranked], w[ranked])
        ),
        "cost_bn": float(wsum(package + duty, w) / 1e9),
        "offset": float(wsum(both, w) / wsum(loss, w)),
        "bottom_three_loss_offset": float(
            wsum(both[bottom3], w[bottom3]) / wsum(loss[bottom3], w[bottom3])
        ),
        "share_uncompensated": float(score.uncompensated_share_overall),
    }


def distributional_weights(base, cost, mt) -> dict:
    """Weighted value of a pound under each instrument at a common cost.

    Each household is weighted by mean equivalised income over its decile's
    mean, the marginal valuation implied by log utility. Payments above a
    household's loss count in full, unlike in the offset metric.
    """
    w, income = base.weight, base.equiv_income_ahc
    ranked = (base.decile >= 1) & (base.decile <= 10)
    mean = wmean(income[ranked], w[ranked])
    weight = np.zeros(base.n)
    for d in range(1, 11):
        sel = base.decile == d
        weight[sel] = mean / wmean(income[sel], w[sel])
    envelope = wsum(pol.ENACTED_PACKAGE.gain(base, cost, mt), w) / 1e9
    out = {}
    for policy in (pol.ENACTED_PACKAGE, *pol.POLICIES.values()):
        _, gain = pol.score_policy_at_envelope(base, cost, mt, policy, envelope)
        out[policy.key] = float(
            wsum((gain * weight)[ranked], w[ranked]) / wsum(gain[ranked], w[ranked])
        )
    return out


#: Relative weight of each month within its quarter in an alternative seasonal
#: profile that rises towards midwinter, January first: (gas, electricity).
WITHIN_QUARTER_ALTERNATIVE = (
    (
        0.130,
        0.115,
        0.105,
        0.090,
        0.075,
        0.055,
        0.035,
        0.030,
        0.045,
        0.090,
        0.115,
        0.115,
    ),
    (
        0.105,
        0.100,
        0.095,
        0.080,
        0.077,
        0.073,
        0.062,
        0.062,
        0.066,
        0.090,
        0.093,
        0.097,
    ),
)


def seasonal_check(base, cost) -> dict:
    """The observed window with a different split of quarters into months.

    Official statistics give quarterly shares only. The window opens in March
    and closes in February, so the split of the first quarter matters.
    """
    s = scen.SCENARIOS["realised_2026"]
    weights = []
    for fuel, months in zip(
        ("gas", "electricity"), WITHIN_QUARTER_ALTERNATIVE, strict=True
    ):
        monthly = []
        for q, share in enumerate(scen.QUARTERLY_CONSUMPTION_SHARES[fuel]):
            part = months[3 * q : 3 * q + 3]
            monthly += [share * m / sum(part) for m in part]
        weights.append(
            scen.quarterly_consumption_weights(s.window_months, tuple(monthly))
        )
    alternative = dataclasses.replace(
        s,
        pass_through=dataclasses.replace(
            s.pass_through,
            consumption_weights_gas=weights[0],
            consumption_weights_electricity=weights[1],
        ),
    )
    _, other = run_scenario(base, alternative)
    return {
        "aggregate_bn": float(wsum(cost.total, base.weight) / 1e9),
        "alternative_aggregate_bn": float(wsum(other.total, base.weight) / 1e9),
    }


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
        in_scotland = np.asarray(base.country).astype(str) == "SCOTLAND"
        ep["household_energy_payment_recipients_scotland_m"] = float(
            base.weight[(hep > 0) & in_scotland].sum() / 1e6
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
        (out / "tariff_context.json").write_text(
            json.dumps(tariff_context(base, cost, mt), indent=2)
        )
        if forecast == "central":
            (out / "price_checks.json").write_text(
                json.dumps(price_checks(base), indent=2)
            )
            (out / "fixed_tariffs.json").write_text(
                json.dumps(fixed_tariff_check(base, cost), indent=2)
            )
            (out / "rescaled_spending.json").write_text(
                json.dumps(rescaled_spending(base, scenario), indent=2)
            )
            (out / "survey_profile.json").write_text(
                json.dumps(survey_profile(base, scenario, mt), indent=2)
            )
            (out / "duty_check.json").write_text(
                json.dumps(duty_check(base, cost, mt), indent=2)
            )
            (out / "distributional_weights.json").write_text(
                json.dumps(distributional_weights(base, cost, mt), indent=2)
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
    (RESULTS / "realised_2026" / "seasonal_check.json").write_text(
        json.dumps(seasonal_check(base, cost), indent=2)
    )
    (RESULTS / "realised_2026" / "equal_cost.json").write_text(
        json.dumps(equal_cost(base, cost, mt), indent=2)
    )


if __name__ == "__main__":
    main()
