"""Emit the numeric macros the revised (observed-price) manuscript cites.

Every macro is read from a results file written by the analysis scripts, or is
computed from :mod:`uk_iran_conflict.observed`, and its source is recorded in a
comment beside it. No figure in the main text is typed by hand. Run after the
pipeline (``run_incidence`` .. ``run_grid``); writes ``paper/values_cesifo.tex``.

Macros are prefixed ``\\cv`` so they cannot collide with the ``\\gen`` macros of
the legacy emitter, which describe the structural specification.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

from uk_iran_conflict import observed as obs
from uk_iran_conflict import policies as pol
from uk_iran_conflict import scenarios as scen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
RESULTS = ROOT / "results"
OUT = ROOT / "paper" / "values_cesifo.tex"

CENTRAL = "projected_2027"
OBSWIN = "realised_2026"
STRUCTURAL = "realised_2026_structural"
PEAK = "realised_2026_peak_fuel"

_lines: list[str] = []
_seen: set[str] = set()


def _name_ok(name: str) -> None:
    if not name.isalpha():
        raise ValueError(f"macro name must be letters only: {name}")
    if name in _seen:
        raise ValueError(f"duplicate macro {name}")
    _seen.add(name)


def emit(name: str, value: str, source: str) -> None:
    _name_ok(name)
    if any(line.startswith(f"\\newcommand{{\\cv{name}}}") for line in _lines):
        raise ValueError(f"macro {name} is emitted twice")
    _lines.append(f"\\newcommand{{\\cv{name}}}{{{value}}} % {source}")


def gbp(x: float) -> str:
    """Whole pounds with a LaTeX thousands separator."""
    v = int(round(x))
    s = f"{abs(v):,}".replace(",", "{,}")
    return ("-" if v < 0 else "") + s


def num(x: float, dp: int = 1) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        raise ValueError("NaN reached the emitter")
    return f"{x:.{dp}f}"


def pct(x: float, dp: int = 1) -> str:
    """A share in [0, 1] as a percentage number (no sign)."""
    return num(100.0 * x, dp)


def load(path: str) -> dict:
    return json.loads((RESULTS / path).read_text())


def maybe(path: str) -> dict | None:
    p = RESULTS / path
    return json.loads(p.read_text()) if p.exists() else None


def share(x: float) -> float:
    """Shares are stored either in [0, 1] or in per cent; normalise to [0, 1]."""
    return x / 100.0 if x > 1.0 else x


# ---------------------------------------------------------------------------
# Observed prices (no microdata)
# ---------------------------------------------------------------------------


def observed_prices() -> None:
    src = "uk_iran_conflict.observed"
    r = obs.OBSERVED_CAP_RATES
    for q, nm in (
        ("2026Q2", "QTwo"),
        ("2026Q3", "QThree"),
        ("2026Q4", "QFour"),
        ("2027Q1", "QOneNext"),
    ):
        emit(
            f"Cap{nm}Published",
            gbp(r[q].announced_typical_gbp),
            src + " Ofgem announced typical bill",
        )
        emit(
            f"Cap{nm}Restated",
            gbp(r[q].dual_fuel_bill_gbp),
            src + " restated at 5% VAT",
        )
    gas, elec = obs.cap_factor_by_quarter()
    for q, nm in (("2026Q3", "QThree"), ("2026Q4", "QFour"), ("2027Q1", "QOneNext")):
        emit(f"GasFactor{nm}", pct(gas[q], 0), src + ".cap_factor_by_quarter gas")
        emit(
            f"ElecFactor{nm}",
            pct(elec[q], 0),
            src + ".cap_factor_by_quarter electricity",
        )
    cf = r[obs.COUNTERFACTUAL_QUARTER]
    emit("CapQTwoGas", gbp(cf.gas_bill_gbp), src)
    emit("CapQTwoElec", gbp(cf.electricity_bill_gbp), src)

    base_p, base_d, _ = obs.PUMP_MONTHLY_P_PER_LITRE[obs.PUMP_BASE_MONTH]
    emit("PumpBasePetrol", num(base_p, 1), src + " Feb 2026 monthly mean, p/litre")
    emit("PumpBaseDiesel", num(base_d, 1), src)
    pk_p, pk_d, _ = obs.PUMP_MONTHLY_P_PER_LITRE["2026-10"]
    emit("PumpPeakPetrol", num(pk_p, 1), src + " Oct 2026 monthly mean")
    emit("PumpPeakDiesel", num(pk_d, 1), src)
    months = scen.MODELLED_WINDOW_MONTHS
    peak = obs.pump_peak(months)
    mean = obs.pump_window_mean(months)
    emit("PumpPeakPetrolPct", pct(peak[0], 0), src + ".pump_peak")
    emit("PumpPeakDieselPct", pct(peak[1], 0), src + ".pump_peak")
    emit("PumpMeanPetrolPct", pct(mean[0], 0), src + ".pump_window_mean")
    emit("PumpMeanDieselPct", pct(mean[1], 0), src + ".pump_window_mean")
    emit("FuelDuty", num(obs.FUEL_DUTY_P_PER_LITRE["2026-10"], 2), src)

    # Two-part tariff: unit-rate changes and pre-war standing charges.
    central = scen.get_scenario(OBSWIN)
    pt = central.pass_through
    for fuel, nm, w in (
        ("gas", "Gas", pt.consumption_weights_gas),
        ("electricity", "Elec", pt.consumption_weights_electricity),
    ):
        tp = obs.two_part_shock(fuel, tuple(central.quarter_labels), tuple(w), months)
        emit(f"{nm}UnitChangePct", pct(tp.unit_change, 0), "observed.two_part_shock")
        emit(
            f"{nm}PrewarStandingGbp",
            gbp(tp.prewar_standing_gbp),
            "observed.two_part_shock",
        )
    annual = central.annual_retail_shock
    ag = getattr(annual, "gas_pct_change", None)
    ae = getattr(annual, "electricity_pct_change", None)
    if ag is not None:
        emit("AnnualGasPct", pct(ag, 0), "Scenario.annual_retail_shock (observed)")
        emit("AnnualElecPct", pct(ae, 0), "Scenario.annual_retail_shock (observed)")

    # Wholesale-only attribution: the wholesale allowance's share of each cap,
    # from Ofgem's Annex 1 cost breakdowns (direct debit, 2026 TDCV). Shares
    # are published to the whole per cent; the Q2 allowance is £652 of a
    # £1,641 cap on the 2023 consumption basis.
    wholesale_share = {
        "2026Q2": 652.0 / 1641.0,
        "2026Q3": 0.44,
        "2026Q4": 0.47,
        "2027Q1": 0.56,
    }
    base_ws = wholesale_share["2026Q2"] * cf.published_basis_bill_gbp
    moves = {}
    for q in ("2026Q3", "2026Q4", "2027Q1"):
        total_move = r[q].dual_fuel_bill_gbp - cf.dual_fuel_bill_gbp
        ws = wholesale_share[q] * r[q].published_basis_bill_gbp
        # restate the wholesale move at 5% VAT on both fuels, as the bills are
        moves[q] = ((ws - base_ws) * 1.05, total_move)
    ratios = {q: ws_move / total for q, (ws_move, total) in moves.items()}
    # Weighted by gas consumption over the window's months.
    w_gas = scen.MONTHLY_CONSUMPTION_WEIGHTS_GAS
    by_q: dict[str, float] = {}
    for m, w in zip(months, _monthly_weights(w_gas, months), strict=True):
        q = obs._quarter(m)
        if q in ratios:
            by_q[q] = by_q.get(q, 0.0) + w
    # The wholesale part of the window's whole rise: a ratio of weighted sums.
    wratio = sum(moves[q][0] * w for q, w in by_q.items()) / sum(
        moves[q][1] * w for q, w in by_q.items()
    )
    emit(
        "WholesaleOnlyRatioPct",
        pct(wratio, 0),
        "Ofgem Annex 1 wholesale shares, consumption-weighted",
    )
    # Calendar 2027 on the wholesale allowance alone. Forecasters publish bills,
    # not allowances, so the forecast quarters keep January's other costs.
    other = moves["2027Q1"][1] - moves["2027Q1"][0]
    obs.use_cap_forecasts("central")
    year = obs.all_cap_rates()
    obs.use_cap_forecasts(None)
    weight = {q: 0.0 for q in ("2027Q1", "2027Q2", "2027Q3", "2027Q4")}
    for m in range(1, 13):
        weight[obs._quarter(f"2027-{m:02d}")] += float(w_gas[m - 1])
    rise = {q: year[q].dual_fuel_bill_gbp - cf.dual_fuel_bill_gbp for q in weight}
    share = sum((rise[q] - other) * w for q, w in weight.items()) / sum(
        rise[q] * w for q, w in weight.items()
    )
    shock = load(f"{CENTRAL}/shock.json")
    total = shock["aggregate_cost_bn"]
    fuel = shock["motor_fuel_share_of_loss"] * total
    note = "January's non-wholesale costs held through 2027"
    emit("WholesaleOnlyYearPct", pct(share, 0), note)
    emit("WholesaleOnlyYearAggBn", num((total - fuel) * share + fuel, 1), note)
    emit("WholesaleOnlyRatioMinPct", pct(min(ratios.values()), 0), "Ofgem Annex 1")
    emit("WholesaleOnlyRatioMaxPct", pct(max(ratios.values()), 0), "Ofgem Annex 1")
    return wratio


def _monthly_weights(weights, months):
    if isinstance(weights, dict):
        return [weights.get(m[-2:], weights.get(int(m[-2:]), 0.0)) for m in months]
    seq = list(weights)
    return [seq[int(m[-2:]) - 1] for m in months]


# ---------------------------------------------------------------------------
# Incidence
# ---------------------------------------------------------------------------


def incidence(prefix: str, scenario: str, full: bool) -> dict:
    d = load(f"{scenario}/shock.json")
    src = f"results/{scenario}/shock.json"
    emit(f"{prefix}AggBn", num(d["aggregate_cost_bn"]), src)
    emit(f"{prefix}MeanGbp", gbp(d["mean_loss_gbp"]), src)
    emit(f"{prefix}MeanPct", num(d["mean_loss_pct"], 2), src)
    emit(f"{prefix}FuelShare", pct(share(d["motor_fuel_share_of_loss"]), 0), src)
    fs = share(d["motor_fuel_share_of_loss"])
    emit(f"{prefix}DomBn", num(d["aggregate_cost_bn"] * (1 - fs)), src)
    emit(f"{prefix}FuelBn", num(d["aggregate_cost_bn"] * fs), src)
    if not full:
        dec = {r["decile"]: r for r in d["decile"]}
        emit(f"{prefix}DOnePct", num(dec[1]["mean_loss_pct"], 1), src)
        emit(f"{prefix}DTenPct", num(dec[10]["mean_loss_pct"], 1), src)
        emit(
            f"{prefix}DRatio",
            num(dec[1]["mean_loss_pct"] / dec[10]["mean_loss_pct"], 1),
            src,
        )
        return d
    emit(f"{prefix}GasShare", pct(share(d["gas_share_of_loss"]), 0), src)
    emit(f"{prefix}ElecShare", pct(share(d["electricity_share_of_loss"]), 0), src)
    dom = 1.0 - share(d["motor_fuel_share_of_loss"])
    emit(f"{prefix}DomShare", pct(dom, 0), src)
    emit(f"{prefix}DomMeanGbp", gbp(d["mean_loss_gbp"] * dom), src)
    emit(f"{prefix}FuelMeanGbp", gbp(d["mean_loss_gbp"] * (1 - dom)), src)
    dec = {r["decile"]: r for r in d["decile"]}
    words = {1: "One", 2: "Two", 5: "Five", 9: "Nine", 10: "Ten"}
    for k, w in words.items():
        emit(f"{prefix}D{w}Gbp", gbp(dec[k]["mean_loss_gbp"]), src)
        emit(f"{prefix}D{w}Pct", num(dec[k]["mean_loss_pct"], 2), src)
    emit(
        f"{prefix}DRatio",
        num(dec[1]["mean_loss_pct"] / dec[10]["mean_loss_pct"], 1),
        src,
    )
    emit(
        f"{prefix}DTwoRatio",
        num(dec[2]["mean_loss_pct"] / dec[10]["mean_loss_pct"], 1),
        src,
    )
    emit(
        f"{prefix}DCashRatio",
        num(dec[10]["mean_loss_gbp"] / dec[1]["mean_loss_gbp"], 1),
        src,
    )
    mono = all(
        dec[k + 1]["mean_loss_gbp"] > dec[k]["mean_loss_gbp"] for k in range(1, 10)
    )
    emit(
        f"{prefix}CashMonotone",
        "rises at every step" if mono else "is not monotone",
        src,
    )
    emit(
        f"{prefix}DOneNonPos",
        pct(dec[1]["zero_or_negative_income_share"], 1),
        src + " decile 1 non-positive equivalised income",
    )
    emit(f"{prefix}MeansTestedSharePct", pct(d["means_tested_share"], 0), src)
    cov = d["coverage"]
    emit(f"{prefix}ExcludedM", num(cov["households_m"], 2), src)
    emit(f"{prefix}ExcludedPct", pct(cov["share_of_households"], 1), src)
    emit(
        f"{prefix}HouseholdsM",
        num(cov["covered_households_m"] + cov["households_m"], 2),
        src,
    )
    mfm = d["motor_fuel_margins"]
    emit(f"{prefix}ZeroFuelDOne", pct(mfm["zero_fuel_share_by_decile"][0], 0), src)
    emit(f"{prefix}ZeroFuelDTen", pct(mfm["zero_fuel_share_by_decile"][-1], 0), src)
    emit(
        f"{prefix}MeansTestedLossShare", pct(mfm["means_tested_share_of_loss"], 0), src
    )
    emit(f"{prefix}MeansTestedZeroFuel", pct(mfm["means_tested_zero_share"], 0), src)
    domdec = {r["decile"]: r for r in d["decile_domestic_only"]}
    emit(
        f"{prefix}DomDRatio",
        num(domdec[1]["mean_loss_pct"] / domdec[10]["mean_loss_pct"], 1),
        src,
    )
    disp = d["dispersion"]
    emit(f"{prefix}BetweenRange", num(disp["between_decile_range_pp"], 1), src)
    emit(f"{prefix}WithinRange", num(disp["mean_within_decile_range_pp"], 1), src)
    emit(
        f"{prefix}WithinRangeExOne",
        num(disp["mean_within_decile_range_excl_d1_pp"], 1),
        src,
    )
    ex_one = [dec[k]["mean_loss_pct"] for k in range(2, 11)]
    emit(f"{prefix}BetweenRangeExOne", num(max(ex_one) - min(ex_one), 1), src)
    intra = {r["decile"]: r for r in d["intra_decile"]}
    emit(f"{prefix}DOnePNinety", num(intra[1]["p90_loss_pct"], 1), src)
    emit(f"{prefix}DOneMedian", num(intra[1]["p50_loss_pct"], 1), src)
    emit(f"{prefix}DOneAboveFive", pct(intra[1]["share_above_5pct"], 0), src)
    regions = sorted(d["region"], key=lambda r: r["mean_loss_gbp"])
    nice = {
        "LONDON": "London",
        "SOUTH_EAST": "the South East",
        "NORTH_EAST": "the North East",
        "YORKSHIRE": "Yorkshire and the Humber",
        "WALES": "Wales",
        "NORTHERN_IRELAND": "Northern Ireland",
        "EAST_OF_ENGLAND": "the East of England",
        "SOUTH_WEST": "the South West",
        "NORTH_WEST": "the North West",
        "SCOTLAND": "Scotland",
        "EAST_MIDLANDS": "the East Midlands",
        "WEST_MIDLANDS": "the West Midlands",
    }
    lo, hi = regions[0], regions[-1]
    emit(f"{prefix}RegionLowName", nice[lo["name"]], src)
    emit(f"{prefix}RegionLowGbp", gbp(lo["mean_loss_gbp"]), src)
    emit(f"{prefix}RegionHighName", nice[hi["name"]], src)
    emit(f"{prefix}RegionHighGbp", gbp(hi["mean_loss_gbp"]), src)
    by_pct = sorted(d["region"], key=lambda r: r["mean_loss_pct"])
    emit(f"{prefix}RegionHighPctName", nice[by_pct[-1]["name"]], src)
    emit(f"{prefix}RegionHighPct", num(by_pct[-1]["mean_loss_pct"], 1), src)
    emit(f"{prefix}RegionLowPct", num(by_pct[0]["mean_loss_pct"], 1), src)
    return d


# ---------------------------------------------------------------------------
# Policies
# ---------------------------------------------------------------------------

POLICY_NAMES = {
    "social_tariff": "SocialTariff",
    "jrf_block": "Jrf",
    "whd_expansion": "Whd",
    "vat_zero": "Vat",
    "ippr_rebate": "Rebate",
    "enacted_package": "Enacted",
}


def policies(scenario: str = CENTRAL, prefix: str = "") -> dict:
    out = {}
    for key, nm0 in POLICY_NAMES.items():
        nm = prefix + nm0
        p = load(f"{scenario}/{key}.json")
        src = f"results/{scenario}/{key}.json"
        out[key] = p
        emit(f"{nm}CostBn", num(p["cost_bn"]), src)
        emit(f"{nm}OffsetPct", pct(p["share_of_aggregate_loss_offset"], 0), src)
        emit(f"{nm}BottomThreePct", pct(p["share_to_bottom_three"], 0), src)
        emit(f"{nm}UncompPct", pct(p["uncompensated_share_overall"], 0), src)
        emit(f"{nm}FullPct", pct(p["fully_compensated_share"], 0), src)
        emit(f"{nm}ResidualMeanGbp", gbp(p["mean_residual_loss_gbp"]), src)
        emit(f"{nm}CostPerPound", num(p["cost_per_pound_decile_one"], 1), src)
        per_bn = 100.0 * p["share_of_aggregate_loss_offset"] / p["cost_bn"]
        emit(f"{nm}OffsetPerBn", num(per_bn, 1), src + " offset pp per £bn")
        emit(f"{nm}OverpaidSpendPct", pct(p["overcompensated_share_of_spend"], 0), src)
        unc = p["uncompensated_by_decile"]
        emit(f"{nm}UncompDOnePct", pct(unc["1"], 0), src + " decile 1")
        emit(f"{nm}UncompDTenPct", pct(unc["10"], 0), src + " decile 10")
    e = out["enacted_package"]
    src = f"results/{scenario}/enacted_package.json"
    if prefix:
        emit(prefix + "VatReliefBn", num(e["electricity_vat_relief_bn"], 2), src)
        return out
    emit("HepBn", num(e["household_energy_payment_bn"], 2), src)
    emit("HepRecipientsM", num(e["household_energy_payment_recipients_m"], 1), src)
    emit(
        "HepScotlandM",
        num(e["household_energy_payment_recipients_scotland_m"], 2),
        src,
    )
    emit("VatReliefBn", num(e["electricity_vat_relief_bn"], 2), src)
    emit("EnactedEligiblePct", pct(e["eligible_share"], 0), src)
    st = out["social_tariff"]
    emit("SocialTariffEligibleM", num(st["eligible_households_m"], 1), src)
    emit("SocialTariffGainRecipientGbp", gbp(st["mean_gain_if_recipient_gbp"]), src)
    emit("SocialTariffLossRecipientGbp", gbp(st["mean_loss_if_recipient_gbp"]), src)
    emit(
        "SocialTariffOverpaidRecipPct",
        pct(st["overcompensated_share_of_recipients"], 0),
        src,
    )
    j = out["jrf_block"]
    emit("JrfStatedBn", num(j["stated_cost_bn"], 1), src)
    return out


# ---------------------------------------------------------------------------
# Robustness rows (variants, structural, elasticity)
# ---------------------------------------------------------------------------


SCORECARD_ROWS = (
    ("enacted_package", "Enacted package"),
    ("social_tariff", "Means-tested social tariff (35\\%)"),
    ("jrf_block", "Universal discounted block (after JRF)"),
    ("whd_expansion", "Warm Home Discount top-up (\\pounds 150)"),
    ("vat_zero", "VAT zero-rating, all domestic energy"),
    ("ippr_rebate", "Flat rebate (\\pounds 183)"),
)


def scorecard(pols: dict) -> None:
    """The main-text scorecard: one row per instrument, central specification."""
    out = [
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        " & Cost & Loss & Offset & Spend to & Losers & Losers \\\\",
        " & & offset & per \\pounds bn & D1--3 & uncomp. & uncomp. \\\\",
        "Instrument & \\pounds bn & \\% & pp & \\% & all, \\% & D1, \\% \\\\",
        "\\midrule",
    ]
    for key, label in SCORECARD_ROWS:
        p = pols[key]
        row = [
            label,
            num(p["cost_bn"]),
            pct(p["share_of_aggregate_loss_offset"], 0),
            num(100.0 * p["share_of_aggregate_loss_offset"] / p["cost_bn"], 1),
            pct(p["share_to_bottom_three"], 0),
            pct(p["uncompensated_share_overall"], 0),
            pct(p["uncompensated_by_decile"]["1"], 0),
        ]
        out.append(" & ".join(row) + " \\\\")
        if key == "enacted_package":
            out.append("\\midrule")
    out += ["\\bottomrule", "\\end{tabular}"]
    path = ROOT / "paper" / "tables" / "tab_cesifo_scorecard.tex"
    path.write_text(
        "% Generated by analysis/emit_cesifo_values.py from "
        "results/projected_2027/*.json\n" + "\n".join(out) + "\n"
    )


#: Label of each instrument in the equal-cost table, with the parameter value
#: that brings its cost to the common one.
EQUAL_COST_ROWS = (
    ("enacted_package", "Enacted package", lambda p: "as enacted"),
    (
        "social_tariff",
        "Means-tested social tariff",
        lambda p: f"{p:.0f}\\% discount",
    ),
    (
        "jrf_block",
        "Universal discounted block",
        lambda p: (
            f"{p:.0f}\\% gas, "
            f"{p * pol.JRF_ELECTRICITY_DISCOUNT / pol.JRF_GAS_DISCOUNT:.0f}"
            "\\% elec."
        ),
    ),
    (
        "whd_expansion",
        "Warm Home Discount top-up",
        lambda p: f"\\pounds {p:.0f} payment",
    ),
    (
        "vat_zero",
        "VAT cut, all domestic energy",
        lambda p: f"{p:.1f}-point cut",
    ),
    ("ippr_rebate", "Flat rebate", lambda p: f"\\pounds {p:.0f} payment"),
)


def equal_cost() -> None:
    """Instruments rescaled to the enacted package's cost: table and macros."""
    src = f"results/{CENTRAL}/equal_cost.json"
    d = load(f"{CENTRAL}/equal_cost.json")
    weights = load(f"{CENTRAL}/distributional_weights.json")
    out = [
        "\\begin{tabular}{llrrrrrr}",
        "\\toprule",
        " & & Loss & Above & D1--3 loss & Weighted & Losers & Losers \\\\",
        " & Parameter at & offset & loss & offset & value & uncomp. & uncomp. \\\\",
        "Instrument & common cost & \\% & \\% & \\% & of \\pounds 1 "
        "& all, \\% & D1, \\% \\\\",
        "\\midrule",
    ]
    for key, label, describe in EQUAL_COST_ROWS:
        p = d["policies"][key]
        # Zero-rating is the most a VAT cut can give, and it costs slightly less
        # than the package. That row is shown at its maximum and the caption says
        # so; any other instrument falling short is an error.
        at_maximum = not p["reaches_envelope"]
        if at_maximum and key != "vat_zero":
            raise ValueError(f"{key} cannot reach the common cost")
        nm = "Eq" + POLICY_NAMES[key]
        cells = {
            "OffsetPct": num(100 * p["share_of_aggregate_loss_offset"], 1),
            "ExcessPct": num(100 * p["overcompensated_excess_bn"] / p["cost_bn"], 1),
            "BottomThreeOffsetPct": pct(p["bottom_three_loss_offset"], 0),
            "BottomThreePct": pct(p["share_to_bottom_three"], 0),
            "UncompPct": pct(p["uncompensated_share_overall"], 0),
            "UncompDOnePct": pct(p["uncompensated_by_decile"]["1"], 0),
        }
        for suffix, value in cells.items():
            emit(nm + suffix, value, src)
        cells["BottomThreePct"] = num(weights[key], 2)
        parameter = describe(p["implied_parameter"])
        if key == "vat_zero":
            emit("EqVatCostBn", num(p["cost_bn"], 2), src)
            if at_maximum:
                parameter += " (max.)"
        out.append(" & ".join([label, parameter, *cells.values()]) + " \\\\")
        if key == "enacted_package":
            out.append("\\midrule")
    out += ["\\bottomrule", "\\end{tabular}"]
    path = ROOT / "paper" / "tables" / "tab_cesifo_equal_cost.tex"
    path.write_text(
        f"% Generated by analysis/emit_cesifo_values.py from {src}\n"
        + "\n".join(out)
        + "\n"
    )
    emit("EqEnvelopeBn", num(d["envelope_bn"], 2), src)
    social = d["policies"]["social_tariff"]["implied_parameter"]
    emit("EqSocialTariffDiscountPct", num(social, 0), src)
    whd = d["policies"]["whd_expansion"]["implied_parameter"]
    emit("EqWhdPaymentGbp", gbp(whd), src)
    wsrc = f"results/{OBSWIN}/equal_cost.json"
    window = load(f"{OBSWIN}/equal_cost.json")["policies"]
    for key in ("enacted_package", "social_tariff"):
        p, nm = window[key], "EqW" + POLICY_NAMES[key]
        offset = 100 * p["share_of_aggregate_loss_offset"]
        emit(nm + "OffsetPct", num(offset, 1), wsrc)
        emit(nm + "BottomThreeOffsetPct", pct(p["bottom_three_loss_offset"], 0), wsrc)
    context_src = f"results/{CENTRAL}/tariff_context.json"
    c = load(f"{CENTRAL}/tariff_context.json")
    emit("TariffExcessBn", num(c["excess_bn"], 1), context_src)
    for name, field in (
        ("TariffEligibleLossPct", "eligible_share_of_loss"),
        ("TariffEligibleOffsetPct", "eligible_loss_offset"),
        ("TariffBottomThreeOffsetPct", "tariff_bottom_three_offset"),
        ("RebateAtTariffOffsetPct", "rebate_at_tariff_cost_offset"),
        ("RebateAtTariffBottomThreePct", "rebate_at_tariff_cost_bottom_three_offset"),
    ):
        emit(name, pct(c[field], 0), context_src)
    season_src = f"results/{OBSWIN}/seasonal_check.json"
    season = load(f"{OBSWIN}/seasonal_check.json")
    emit("SeasonalAltAggBn", num(season["alternative_aggregate_bn"], 1), season_src)
    check_src = f"results/{CENTRAL}/price_checks.json"
    k = load(f"{CENTRAL}/price_checks.json")
    emit("PeakPumpAggBn", num(k["peak_fuel_aggregate_bn"], 1), check_src)
    emit("MedianGbp", gbp(k["median_loss_gbp"]), check_src)
    fixed_src = f"results/{CENTRAL}/fixed_tariffs.json"
    fixed = load(f"{CENTRAL}/fixed_tariffs.json")
    emit("FixedEvenGbp", gbp(fixed["even"]["mean_gbp"]), fixed_src)
    emit("FixedEvenRatio", num(fixed["even"]["ratio"], 1), fixed_src)
    emit("FixedTopGbp", gbp(fixed["top_half"]["mean_gbp"]), fixed_src)
    emit("FixedTopRatio", num(fixed["top_half"]["ratio"], 1), fixed_src)
    ons_src = f"results/{CENTRAL}/rescaled_spending.json"
    ons = load(f"{CENTRAL}/rescaled_spending.json")
    emit("COnsMeanGbp", gbp(ons["ons_both_levels"]["mean_gbp"]), ons_src)
    emit("COnsAggBn", num(ons["ons_both_levels"]["aggregate_bn"], 1), ons_src)
    emit("COnsRatio", num(ons["ons_both_levels"]["ratio"], 1), ons_src)
    emit("COnsShapeRatio", num(ons["ons_fuel_shape"]["ratio"], 1), ons_src)
    concept_src = f"results/{CENTRAL}/income_concepts.json"
    bhc = load(f"{CENTRAL}/income_concepts.json")["bhc_ranked"]
    emit("BhcRankedDOnePct", num(bhc["decile1_pct"], 2), concept_src)
    emit("BhcRankedDTenPct", num(bhc["decile10_pct"], 2), concept_src)
    survey_src = "results/validation/survey_energy.json"
    check = load("validation/survey_energy.json")
    for name, source in (("Survey", "survey"), ("Model", "model")):
        v = check[source]
        emit(f"{name}Spread", num(v["p90_p10_mean"], 1), survey_src)
        emit(f"{name}TopBottom", num(v["top_to_bottom_spend_ratio"], 1), survey_src)
        emit(f"{name}BudgetRatio", num(v["budget_share_ratio_d1_d10"], 1), survey_src)
        emit(f"{name}RecipientRatio", num(v["recipient_bill_ratio"], 2), survey_src)
        se = num(v["recipient_bill_ratio_se"], 2)
        emit(f"{name}RecipientSe", se, survey_src)
    profile_src = f"results/{CENTRAL}/survey_profile.json"
    v = load(f"{CENTRAL}/survey_profile.json")
    emit("ProfileDOneGbp", gbp(v["mean_gbp_by_decile"][0]), profile_src)
    emit("ProfileDTenGbp", gbp(v["mean_gbp_by_decile"][-1]), profile_src)
    emit("ProfileRatio", num(v["ratio"], 1), profile_src)
    for name, key in (("Social", "social_tariff"), ("Enacted", "enacted_package")):
        emit(f"Profile{name}Pct", pct(v["bottom_three_offset"][key], 0), profile_src)
    loss = load(f"{CENTRAL}/shock.json")
    hep = load(f"{CENTRAL}/enacted_package.json")
    hep_share = hep["household_energy_payment_recipients_m"] / (
        loss["aggregate_cost_bn"] * 1e3 / loss["mean_loss_gbp"]
    )
    emit("HepSharePct", pct(hep_share, 0), f"results/{CENTRAL}/enacted_package.json")
    survey_n = check["survey"]["households"]
    emit("SurveyHouseholds", f"{survey_n:,}".replace(",", "{,}"), survey_src)
    emit("SixMonthFuelBn", num(k["six_month_fuel_bn"], 1), check_src)
    emit("SixMonthFuelGbp", gbp(k["six_month_fuel_mean_gbp"]), check_src)
    emit("PeakPumpDRatio", num(k["peak_fuel_ratio"], 1), check_src)
    duty_src = f"results/{CENTRAL}/duty_check.json"
    k = load(f"{CENTRAL}/duty_check.json")
    emit("DutyReliefP", num(k["relief_p_per_litre"], 1), duty_src)
    emit("DutyReliefBn", num(k["duty_relief_bn"], 1), duty_src)
    emit("DutyBottomThreePct", pct(k["duty_share_to_bottom_three"], 0), duty_src)
    emit("DutyPackageCostBn", num(k["cost_bn"], 1), duty_src)
    emit("DutyPackageOffsetPct", pct(k["offset"], 0), duty_src)
    emit("DutyPackageUncompPct", pct(k["share_uncompensated"], 0), duty_src)
    weight_src = f"results/{CENTRAL}/distributional_weights.json"
    k = load(f"{CENTRAL}/distributional_weights.json")
    for name, key in (
        ("WeightedEnacted", "enacted_package"),
        ("WeightedSocial", "social_tariff"),
        ("WeightedWhd", "whd_expansion"),
        ("WeightedVat", "vat_zero"),
        ("WeightedRebate", "ippr_rebate"),
    ):
        emit(name, num(k[key], 2), weight_src)
    uncompensated = [
        100 * p["uncompensated_share_overall"] for p in d["policies"].values()
    ]
    emit("EqUncompMinPct", num(min(uncompensated), 0), src)
    emit("EqUncompMaxPct", num(max(uncompensated), 0), src)
    shock = load(f"{CENTRAL}/shock.json")
    agg = shock["aggregate_cost_bn"]
    emit(
        "EquivBothPct",
        num(shock["mean_loss_pct_equivalised_both"], 2),
        f"results/{CENTRAL}/shock.json",
    )
    emit("MaxOffsetPerBn", num(100 / agg, 1), "100 / aggregate loss")


#: Specifications that change the income concept, not the price or the spending.
INCOME_CONCEPT_ROWS = {
    "robustness/unequivalised_ahc",
    "robustness/equivalised_bhc",
    "robustness/unequivalised",
}

ROBUSTNESS_ROWS = (
    (CENTRAL, "Calendar 2027, central cap forecasts"),
    ("projected_2027_low", "Calendar 2027, low cap forecasts"),
    ("projected_2027_flat", "Calendar 2027, January 2027 cap held"),
    (OBSWIN, "Observed window: March 2026 -- February 2027"),
    (PEAK, "\\quad pump prices at the October 2026 peak"),
    ("robustness/steady_state", "\\quad January 2027 cap for twelve months"),
    ("robustness/calendar_2026", "\\quad calendar 2026"),
    ("robustness/peak_fuel_calendar_2026", "\\quad calendar 2026, pump peak"),
    ("robustness/ons_fuel", "\\quad motor fuel rescaled to ONS decile shape"),
    ("robustness/ons_levels", "\\quad energy spending rescaled to ONS levels"),
    (
        "robustness/unequivalised_ahc",
        "\\quad income after housing costs, not equivalised",
    ),
    (
        "robustness/equivalised_bhc",
        "\\quad equivalised income before housing costs",
    ),
    (
        "robustness/unequivalised",
        "\\quad model net income, not equivalised",
    ),
    (STRUCTURAL, "\\quad structural cap solve"),
    ("niesr_baseline", "NIESR baseline scenario (structural)"),
    ("niesr_adverse", "NIESR adverse scenario (structural)"),
)

#: Rows after which a rule is drawn.
RULE_AFTER = {"projected_2027_flat", STRUCTURAL}


def robustness_table() -> None:
    out = [
        "\\begin{tabular}{lrrrrr}",
        "\\toprule",
        " & Aggregate & Mean & Share of & Motor-fuel & D1/D10 \\\\",
        "Specification & \\pounds bn & \\pounds & income, \\% & share, \\% "
        "& ratio \\\\",
        "\\midrule",
    ]
    for path, label in ROBUSTNESS_ROWS:
        f = RESULTS / path / "shock.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        dec = {r["decile"]: r for r in d["decile"]}
        row = [
            label,
            num(d["aggregate_cost_bn"]),
            gbp(d["mean_loss_gbp"]),
            num(d["mean_loss_pct"], 2),
            pct(share(d["motor_fuel_share_of_loss"]), 0),
            num(dec[1]["mean_loss_pct"] / dec[10]["mean_loss_pct"], 1),
        ]
        out.append(" & ".join(row) + " \\\\")
        if path in RULE_AFTER:
            out.append("\\midrule")
    shares = []
    ratios = []
    for path_, _ in ROBUSTNESS_ROWS:
        f = RESULTS / path_ / "shock.json"
        if f.exists() and not path_.startswith(("niesr", "projected")):
            d = json.loads(f.read_text())
            dec = {r["decile"]: r for r in d["decile"]}
            shares.append(share(d["motor_fuel_share_of_loss"]))
            if path_ not in INCOME_CONCEPT_ROWS:
                ratios.append(dec[1]["mean_loss_pct"] / dec[10]["mean_loss_pct"])
    emit("SpecFuelShareMin", pct(min(shares), 0), "observed-window rows")
    emit("SpecFuelShareMax", pct(max(shares), 0), "robustness rows excl. NIESR")
    emit(
        "SpecRatioMin",
        num(min(ratios), 1),
        "observed-window rows on the main income concept",
    )
    emit(
        "SpecRatioMax",
        num(max(ratios), 1),
        "observed-window rows on the main income concept",
    )
    out += ["\\bottomrule", "\\end{tabular}"]
    path = ROOT / "paper" / "tables" / "tab_cesifo_robustness.tex"
    path.write_text(
        "% Generated by analysis/emit_cesifo_values.py from results/*/shock.json\n"
        + "\n".join(out)
        + "\n"
    )


def robustness() -> None:
    rows = {
        "Low": "projected_2027_low",
        "Flat": "projected_2027_flat",
        "Structural": STRUCTURAL,
        "Peak": PEAK,
        "Steady": "robustness/steady_state",
        "Symmetric": "realised_2026_symmetric",
        "NiesrBase": "niesr_baseline",
        "NiesrAdverse": "niesr_adverse",
        "Calendar": "robustness/calendar_2026",
        "PeakCalendar": "robustness/peak_fuel_calendar_2026",
        "OnsFuel": "robustness/ons_fuel",
        "OnsLevels": "robustness/ons_levels",
        "Parity": "robustness/mt_fuel_parity",
        "UnequivAhc": "robustness/unequivalised_ahc",
        "EquivBhc": "robustness/equivalised_bhc",
        "Unequiv": "robustness/unequivalised",
    }
    for nm, path in rows.items():
        if (RESULTS / path / "shock.json").exists():
            incidence(nm, path, full=False)

    # Structural specification: cap path it implied for Jan-Mar 2027.
    s = scen.get_scenario(STRUCTURAL)
    try:
        steps = {c.quarter: c for c in s.cap_path}
        emit(
            "StructuralCapQOneNext",
            gbp(steps["2027Q1"].cap_gbp),
            "Scenario.cap_path (structural)",
        )
        emit(
            "StructuralCapBaseline",
            gbp(steps["2027Q1"].baseline_cap_gbp),
            "Scenario.cap_path (structural)",
        )
    except Exception:  # noqa: BLE001 - optional macro
        pass

    el = RESULTS / "sensitivity" / "elasticity.csv"
    with el.open() as f:
        rows_ = {r["spec"]: r for r in csv.DictReader(f)}
    src = "results/sensitivity/elasticity.csv"
    shaved = [float(r["welfare_share_shaved"]) for r in rows_.values()]
    emit("ElasticityShavedMaxPct", pct(max(shaved), 0), src)
    emit(
        "LabShortShavedPct",
        pct(float(rows_["labandeira_short_run"]["welfare_share_shaved"]), 0),
        src,
    )
    emit(
        "PriesShortShavedPct",
        pct(float(rows_["priesmann_short_run"]["welfare_share_shaved"]), 0),
        src,
    )

    def ratio(r):
        return float(r["cv_lower_decile1_pct"]) / float(r["cv_lower_decile10_pct"])

    flatten = 1.0 - ratio(rows_["priesmann_short_run"]) / ratio(rows_["flat_0.0"])
    emit(
        "PriesFlattenPct",
        pct(flatten, 0),
        src + " relative to the sweep's own zero-elasticity row",
    )
    jrf = load("policy_diagnostics.json")["jrf_design"]
    src = "results/policy_diagnostics.json"
    emit("JrfGasDiscountPct", pct(jrf["gas_discount"], 0), src)
    emit("JrfElecDiscountPct", pct(jrf["electricity_discount"], 0), src)
    emit("JrfTypicalGasGbp", gbp(jrf["typical_gas_bill_gbp"]), src)
    emit("JrfTypicalElecGbp", gbp(jrf["typical_electricity_bill_gbp"]), src)
    emit("JrfWholeBillPct", pct(jrf["whole_bill_share_of_households"], 0), src)
    emit(
        "JrfBottomThreeRisePct",
        pct(jrf["bottom_three_gain_over_domestic_rise"], 0),
        src,
    )


def projected() -> None:
    """Calendar-2027 price macros: forecast caps and the annual changes."""
    from run_2027 import MONTHS, window_2027  # noqa: PLC0415

    src = "uk_iran_conflict.observed.CAP_FORECAST_SETS"
    for name, tag in (("central", ""), ("low", "Low")):
        for q, nm in (("2027Q2", "Apr"), ("2027Q3", "Jul"), ("2027Q4", "Oct")):
            emit(f"Fc{tag}{nm}", gbp(obs.CAP_FORECAST_SETS[name][q][0]), src)
    obs.use_cap_forecasts("central")
    s = window_2027("projected_2027")
    rates = obs.all_cap_rates()
    mean_bill = (
        sum(
            rates[q].published_basis_bill_gbp
            for q in ("2027Q1", "2027Q2", "2027Q3", "2027Q4")
        )
        / 4
    )
    emit("FcMeanBill", gbp(mean_bill), src + " with the observed January cap")
    q2 = rates["2027Q2"]
    e2 = (
        obs.TDCV_ELECTRICITY_KWH * q2.electricity_unit_p
        + obs.DAYS_PER_YEAR * q2.electricity_standing_p_day
    ) / 100.0
    g2 = (
        obs.TDCV_GAS_KWH * q2.gas_unit_p + obs.DAYS_PER_YEAR * q2.gas_standing_p_day
    ) / 100.0
    emit("FcAprGas", gbp(g2), "observed.projected_cap_rates 2027Q2 gas")
    emit("FcAprElec", gbp(e2), "observed.projected_cap_rates 2027Q2 electricity")
    pt = s.pass_through
    for fuel, nm, w in (
        ("gas", "Gas", pt.consumption_weights_gas),
        ("electricity", "Elec", pt.consumption_weights_electricity),
    ):
        tp = obs.two_part_shock(fuel, tuple(s.quarter_labels), tuple(w), MONTHS)
        emit(f"P{nm}UnitChangePct", pct(tp.unit_change, 0), "two_part_shock 2027")
    a = s.annual_retail_shock
    emit("PAnnualGasPct", pct(a.gas_pct_change, 0), "calendar-2027 annual change")
    emit("PAnnualElecPct", pct(a.electricity_pct_change, 0), "calendar-2027")
    p, d = s.sustained_pump_changes
    emit("PPumpPetrolPct", pct(p, 0), "pump held at latest observed week")
    emit("PPumpDieselPct", pct(d, 0), "pump held at latest observed week")
    week, petrol, diesel = obs.PUMP_LATEST_WEEK
    emit("PumpLastPetrol", num(petrol, 1), f"DESNZ week of {week}")
    emit("PumpLastDiesel", num(diesel, 1), f"DESNZ week of {week}")
    ci_elec, ci_gas = obs.CORNWALL_APRIL_BY_FUEL
    ci = ci_elec + ci_gas
    emit("FcCornwall", gbp(ci), "observed.CORNWALL_APRIL_BY_FUEL")
    emit("FcCornwallGasSharePct", pct(ci_gas / ci, 0), "CORNWALL_APRIL_BY_FUEL")
    emit("FcAprGasSharePct", pct(g2 / (g2 + e2), 0), "observed.projected_cap_rates")
    obs.use_cap_forecasts(None)


def main() -> None:
    observed_prices()
    incidence("C", CENTRAL, full=True)
    incidence("W", OBSWIN, full=True)
    projected()
    pols = policies()
    policies(OBSWIN, prefix="W")
    scorecard(pols)
    equal_cost()
    concepts = load(f"{CENTRAL}/income_concepts.json")
    for key, nm in (("ahc_ranked", "BhcDRatio"), ("bhc_ranked", "BhcRankedDRatio")):
        src = f"results/{CENTRAL}/income_concepts.json"
        emit(nm, num(concepts[key]["ratio"], 1), src)
    robustness()
    robustness_table()
    defl = load("prewar_deflators.json")
    for k, nm in (
        ("gas", "Gas"),
        ("electricity", "Elec"),
        ("petrol", "Petrol"),
        ("diesel", "Diesel"),
    ):
        emit(f"Deflator{nm}", num(defl[k], 3), "results/prewar_deflators.json")
    agg = load(f"{CENTRAL}/aggregates.json")
    emit(
        "BaseDomesticSpendBn",
        num(agg["aggregate_energy_spend_bn"], 1),
        "aggregates.json",
    )
    emit("BaseFuelSpendBn", num(agg["aggregate_fuel_spend_bn"], 1), "aggregates.json")
    header = [
        "% Generated by analysis/emit_cesifo_values.py. Do not edit by hand.",
        "% Every macro names the results file or module it was read from.",
    ]
    OUT.write_text("\n".join(header + _lines) + "\n")
    print(f"wrote {OUT} ({len(_lines)} macros)")


if __name__ == "__main__":
    main()
