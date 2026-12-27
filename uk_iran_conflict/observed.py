"""Observed retail prices: the Ofgem cap path and DESNZ pump prices.

This module replaces the *structural* identification of the domestic leg (a
pre-war counterfactual cap solved from two post-shock caps through an assumed
monthly gas-peak shape, :func:`uk_iran_conflict.scenarios.solve_cap_calibration`)
with the *observed* retail path, for one reason: the structural solve fails out
of sample. Ofgem announced the January-March 2027 cap on 25 November 2026 at
£2,166 for a typical dual-fuel household; the solved path put that quarter at
about £1,672. The quarter lies inside the modelled window, so the structural
path understated the domestic leg by a margin no sweep in the paper reached.

Two observations make the structural solve unnecessary as well as wrong.

* **The pre-war cap is observed.** The April-June 2026 cap was announced on
  25 February 2026, three days before the war, from a wholesale observation
  window that closed before it. Restated by Ofgem at the typical consumption
  values in force from 1 July 2026 it is £1,477. Holding it flat is the
  no-war counterfactual used here: what households would have paid had the
  cap stayed at its last pre-war level.
* **Every shocked quarter in the window is observed.** July-September 2026,
  October-December 2026 and January-March 2027 have all been announced.

The counterfactual is a choice and is stated as one: a flat pre-war cap
attributes *every* subsequent movement in the cap to the war, including any
movement in network, policy and operating allowances. The structural
specification, which passes through only the wholesale component, is kept as
``realised_2026_structural`` and reported as the alternative.

Electricity VAT. The Government zero-rated domestic electricity from
1 October 2026. That relief is a policy response, not part of the shock, so
every observed electricity bill here is restated at the 5 per cent rate that
the pre-war cap and the microdata's VAT-inclusive baseline spending both carry.
Removing VAT then appears where it belongs: as a policy offset, not as a
smaller shock.

Pump prices are DESNZ weekly road-fuel prices, averaged to calendar months, as
a proportional change on the February 2026 monthly mean. Changes in fuel duty
inside the window are not part of the shock and are netted out (duty change
plus the VAT on it).

Everything here is pure data plus arithmetic; nothing touches microdata.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

#: Typical domestic consumption values in force from 1 July 2026 (Ofgem TDCV),
#: kWh a year. Every cap level in this module is on this basis.
TDCV_ELECTRICITY_KWH: float = 2_500.0
TDCV_GAS_KWH: float = 9_500.0

DAYS_PER_YEAR: float = 365.0

#: The VAT rate on domestic fuel and power before 1 October 2026, and the rate
#: every observed bill is restated at.
DOMESTIC_ENERGY_VAT: float = 0.05


@dataclass(frozen=True, slots=True)
class CapRates:
    """GB-average Direct Debit cap rates for one quarter, VAT-inclusive.

    ``electricity_vat`` records the VAT rate the published electricity rates
    include (0.05 before 1 October 2026, 0.0 after), so that the bill can be
    restated at the common 5 per cent basis.
    """

    quarter: str
    electricity_unit_p: float
    electricity_standing_p_day: float
    gas_unit_p: float
    gas_standing_p_day: float
    electricity_vat: float
    gas_vat: float
    source: str
    announced_typical_gbp: float | None = None

    def _vat_restated(self, value: float, vat: float) -> float:
        return value / (1.0 + vat) * (1.0 + DOMESTIC_ENERGY_VAT)

    @property
    def electricity_bill_gbp(self) -> float:
        """Typical annual electricity bill at 5% VAT, £."""
        raw = (
            TDCV_ELECTRICITY_KWH * self.electricity_unit_p
            + DAYS_PER_YEAR * self.electricity_standing_p_day
        ) / 100.0
        return self._vat_restated(raw, self.electricity_vat)

    @property
    def gas_bill_gbp(self) -> float:
        """Typical annual gas bill at 5% VAT, £."""
        raw = (
            TDCV_GAS_KWH * self.gas_unit_p + DAYS_PER_YEAR * self.gas_standing_p_day
        ) / 100.0
        return self._vat_restated(raw, self.gas_vat)

    @property
    def dual_fuel_bill_gbp(self) -> float:
        return self.electricity_bill_gbp + self.gas_bill_gbp

    @property
    def published_basis_bill_gbp(self) -> float:
        """Typical dual-fuel bill at the VAT rates actually charged, £."""
        elec = (
            TDCV_ELECTRICITY_KWH * self.electricity_unit_p
            + DAYS_PER_YEAR * self.electricity_standing_p_day
        ) / 100.0
        gas = (
            TDCV_GAS_KWH * self.gas_unit_p + DAYS_PER_YEAR * self.gas_standing_p_day
        ) / 100.0
        return elec + gas


_OFGEM = "https://www.ofgem.gov.uk/news/changes-energy-price-cap-between-"

#: Ofgem default tariff cap, GB average, Direct Debit, nil-kWh standing charges
#: excluded, VAT-inclusive rates as published. Unit rates p/kWh, standing
#: charges p/day. Every rate set reproduces Ofgem's published typical bill to
#: within £1 at the stated consumption values.
OBSERVED_CAP_RATES: Mapping[str, CapRates] = {
    "2026Q1": CapRates(
        "2026Q1",
        27.69,
        54.75,
        5.93,
        35.09,
        0.05,
        0.05,
        _OFGEM + "1-january-and-31-march-2026 (announced 21 November 2025)",
        None,
    ),
    "2026Q2": CapRates(
        "2026Q2",
        24.67,
        57.21,
        5.74,
        29.09,
        0.05,
        0.05,
        _OFGEM + "1-april-and-30-june-2026 (announced 25 February 2026; "
        "£1,477 restated at 2026 TDCV)",
        1_477.0,
    ),
    "2026Q3": CapRates(
        "2026Q3",
        26.11,
        57.19,
        7.33,
        29.04,
        0.05,
        0.05,
        _OFGEM + "1-july-and-30-september-2026 (announced 27 May 2026; "
        "restated 1 July 2026)",
        1_663.0,
    ),
    "2026Q4": CapRates(
        "2026Q4",
        26.32,
        54.83,
        7.97,
        29.68,
        0.0,
        0.05,
        _OFGEM + "1-october-and-31-december-2026 (announced 26 August 2026; "
        "electricity zero-rated for VAT)",
        1_723.0,
    ),
    "2027Q1": CapRates(
        "2027Q1",
        32.69,
        54.77,
        10.96,
        29.65,
        0.0,
        0.05,
        _OFGEM + "1-january-and-31-march-2027 (announced 25 November 2026; "
        "electricity zero-rated for VAT)",
        2_166.0,
    ),
}

#: The cap quarter taken as the no-war counterfactual, held flat.
COUNTERFACTUAL_QUARTER: str = "2026Q2"

#: Quarters whose cap was set from a wholesale window closing before the war.
#: Their factor is zero by construction: the observed cap *is* the no-war cap.
PREWAR_QUARTERS: tuple[str, ...] = ("2026Q1", "2026Q2")


def cap_factor_by_quarter(
    rates: Mapping[str, CapRates] | None = None,
    counterfactual: str = COUNTERFACTUAL_QUARTER,
) -> tuple[dict[str, float], dict[str, float]]:
    """Per-quarter proportional bill change against the counterfactual.

    Returns ``(gas, electricity)`` dictionaries keyed by quarter label. Pre-war
    quarters are zero; every later quarter is its observed VAT-restated bill
    over the counterfactual bill, minus one.
    """
    rates = all_cap_rates() if rates is None else rates
    base = rates[counterfactual]
    gas: dict[str, float] = {}
    elec: dict[str, float] = {}
    for quarter, r in rates.items():
        if quarter in PREWAR_QUARTERS:
            gas[quarter] = 0.0
            elec[quarter] = 0.0
            continue
        gas[quarter] = r.gas_bill_gbp / base.gas_bill_gbp - 1.0
        elec[quarter] = r.electricity_bill_gbp / base.electricity_bill_gbp - 1.0
    for quarter in PREWAR_QUARTERS:
        gas.setdefault(quarter, 0.0)
        elec.setdefault(quarter, 0.0)
    return gas, elec


# ---------------------------------------------------------------------------
# Projected caps (calendar 2027)
# ---------------------------------------------------------------------------

#: Published forecasts of the typical dual-fuel Direct Debit bill for the cap
#: quarters after the last announced one, ``quarter -> (typical bill £ at the
#: VAT rates then in force, electricity VAT rate, source)``. These are
#: forecasts, not observations, and are kept apart from
#: :data:`OBSERVED_CAP_RATES` so that no observed-window result can read them.
_CI = "https://www.cornwall-insight.com/predictions-and-insights-into-the-default-tariff-cap/"
_EON = "https://www.eonnext.com/electricity-and-gas/price-cap/predictions"
_UW = "https://uw.co.uk/energy/the-energy-price-cap"

#: Forecast sets. Each forecaster states the 2026 typical consumption values
#: (2,500 kWh electricity, 9,500 kWh gas). The second field is the electricity
#: VAT rate the forecast bill is read as including. It only restates the bill;
#: the VAT relief itself is dated by month in ``policies``.
CAP_FORECAST_SETS: dict[str, dict[str, tuple[float, float, str]]] = {
    # E.ON Next, the latest full-year set. It states that electricity is
    # zero-rated to 30 June 2027. Cornwall Insight's April forecast (£2,150.61,
    # from prices on 23 November 2026) is older and is kept below as a check on
    # the fuel split.
    "central": {
        "2027Q2": (2_127.0, 0.0, _EON + " (21 December 2026)"),
        "2027Q3": (1_963.0, 0.05, _EON + " (21 December 2026)"),
        "2027Q4": (1_955.0, 0.05, _EON + " (21 December 2026)"),
    },
    # UW, the lowest of the published sets. Its page says electricity VAT is
    # zero until 31 March 2027, before the extension to 30 June, so the April
    # figure is read as including five per cent.
    "low": {
        "2027Q2": (2_076.0, 0.05, _UW + " (17 December 2026)"),
        "2027Q3": (1_852.0, 0.05, _UW + " (17 December 2026)"),
        "2027Q4": (1_860.0, 0.05, _UW + " (17 December 2026)"),
    },
}

#: Cornwall Insight's April-June 2027 forecast by fuel, £ (electricity, gas).
#: The only published fuel split; used to check the split assumed here.
CORNWALL_APRIL_BY_FUEL: tuple[float, float] = (1_047.00, 1_103.61)

#: The forecast set in force. Empty by default, so nothing outside a
#: calendar-2027 run can see a forecast quarter.
CAP_FORECASTS: dict[str, tuple[float, float, str]] = {}


def use_cap_forecasts(name: str | None) -> None:
    """Select a forecast set (``None`` clears it), or ``"flat"``.

    ``"flat"`` holds the January-March 2027 cap rates for the rest of 2027,
    the upper path in the absence of any forecast decline.
    """
    CAP_FORECASTS.clear()
    if name is None:
        return
    if name == "flat":
        a = OBSERVED_CAP_RATES[PROJECTION_ANCHOR_QUARTER]
        for q, vat in (("2027Q2", 0.0), ("2027Q3", 0.05), ("2027Q4", 0.05)):
            e = (
                TDCV_ELECTRICITY_KWH * a.electricity_unit_p
                + DAYS_PER_YEAR * a.electricity_standing_p_day
            ) / 100.0
            e = e / (1 + a.electricity_vat) * (1 + vat)
            g = (
                TDCV_GAS_KWH * a.gas_unit_p + DAYS_PER_YEAR * a.gas_standing_p_day
            ) / 100.0
            CAP_FORECASTS[q] = (e + g, vat, "January-March 2027 cap held")
        return
    CAP_FORECASTS.update(CAP_FORECAST_SETS[name])


#: The last observed quarter, whose rates the projections are scaled from.
PROJECTION_ANCHOR_QUARTER: str = "2027Q1"


def projected_cap_rates(quarter: str) -> CapRates:
    """Cap rates for a forecast quarter.

    Standing charges are held at the anchor quarter's level and both unit
    rates are scaled by one common factor, so that the typical bill at the
    VAT rates in force matches the published forecast. Forecasters publish a
    typical bill rather than rates by fuel, so the fuel split is an
    assumption: it carries the anchor quarter's relative unit rates forward.
    """
    target, elec_vat, source = CAP_FORECASTS[quarter]
    a = OBSERVED_CAP_RATES[PROJECTION_ANCHOR_QUARTER]
    # Anchor rates restated to the forecast quarter's electricity VAT rate.
    e_unit = a.electricity_unit_p / (1 + a.electricity_vat) * (1 + elec_vat)
    e_sc = a.electricity_standing_p_day / (1 + a.electricity_vat) * (1 + elec_vat)
    standing = DAYS_PER_YEAR * (e_sc + a.gas_standing_p_day) / 100.0
    units = (TDCV_ELECTRICITY_KWH * e_unit + TDCV_GAS_KWH * a.gas_unit_p) / 100.0
    k = (target - standing) / units
    return CapRates(
        quarter,
        e_unit * k,
        e_sc,
        a.gas_unit_p * k,
        a.gas_standing_p_day,
        elec_vat,
        a.gas_vat,
        source,
        target,
    )


def all_cap_rates() -> dict[str, CapRates]:
    """Observed caps plus the projected quarters, observed taking precedence."""
    out = {q: projected_cap_rates(q) for q in CAP_FORECASTS}
    out.update(OBSERVED_CAP_RATES)
    return dict(sorted(out.items()))


# ---------------------------------------------------------------------------
# Pump prices
# ---------------------------------------------------------------------------

#: DESNZ weekly road fuel prices, ULSP and ULSD, monthly means, p/litre.
#: ``month -> (petrol, diesel, n_weeks)``. Weeks are assigned to the month of
#: their week-commencing date. Source: DESNZ, Weekly road fuel prices, dataset
#: updated 22 December 2026,
#: https://www.gov.uk/government/statistics/weekly-road-fuel-prices
#: (CSV: https://assets.publishing.service.gov.uk/media/6b29431fe5a4867a05ed2a3b/CSV__2018_-__.csv).
#: December 2026 is three weeks (w/c 7, 14 and 21 December).
PUMP_MONTHLY_P_PER_LITRE: Mapping[str, tuple[float, float, int]] = {
    "2025-11": (135.04, 143.82, 4),
    "2025-12": (136.34, 145.72, 5),
    "2026-01": (133.24, 142.47, 4),
    "2026-02": (131.60, 141.12, 4),
    "2026-03": (140.21, 158.67, 5),
    "2026-04": (156.86, 189.99, 4),
    "2026-05": (157.45, 187.14, 4),
    "2026-06": (155.30, 176.44, 5),
    "2026-07": (152.19, 167.59, 4),
    "2026-08": (161.42, 181.98, 5),
    "2026-09": (169.50, 192.55, 4),
    "2026-10": (174.70, 199.53, 4),
    "2026-11": (166.00, 195.37, 5),
    "2026-12": (150.84, 184.63, 3),
}

#: The pre-war month every pump change is measured from.
PUMP_BASE_MONTH: str = "2026-02"

#: Fuel duty, p/litre, by month. The 5p cut (52.95p) was extended to
#: 31 December 2026 (amended rates, 22 May 2026) and again to 30 June 2027 at
#: the Autumn Budget 2026, cancelling the steps planned for 1 January and
#: 1 March 2027, so no duty change falls inside the window; the DESNZ series
#: records 52.95p in every week to 21 December 2026. Carried so the netting is
#: explicit. Sources:
#: https://www.gov.uk/government/publications/amended-fuel-duty-rates-for-2026-to-2027/amended-fuel-duty-rates-2026-to-2027
#: https://www.gov.uk/government/publications/fuel-duty-extension-to-the-cut-in-rates-to-july-2027/extension-to-the-cut-in-fuel-duty-rates-to-july-2027
FUEL_DUTY_P_PER_LITRE: Mapping[str, float] = {
    f"{y}-{m:02d}": 52.95
    for y, ms in ((2025, range(11, 13)), (2026, range(1, 13)), (2027, range(1, 3)))
    for m in ms
}

#: Fuel duty planned for 2027 before the conflict, p/litre, by month: the steps
#: of the November 2025 Budget (55.95p from 1 December 2026, 57.95p from
#: 1 March 2027). The RPI uprating then due on 1 April 2027 had no published
#: rate, so it is left out, which understates the duty relief slightly. From
#: 1 July 2027 the announced rate is 57.95p plus RPI, as in the earlier plan, so
#: there is no relief in the second half. Source:
#: https://www.gov.uk/government/publications/fuel-duty-rates-for-2026-to-2027/fuel-duty-rates-2026-to-2027
PLANNED_DUTY_2027_P_PER_LITRE: Mapping[str, float] = {
    "2027-01": 55.95,
    "2027-02": 55.95,
    "2027-03": 57.95,
    "2027-04": 57.95,
    "2027-05": 57.95,
    "2027-06": 57.95,
}


def duty_relief_p_per_litre() -> float:
    """Mean 2027 pump-price saving from the cancelled duty steps, VAT included."""
    current = FUEL_DUTY_P_PER_LITRE[PUMP_BASE_MONTH]
    steps = [p - current for p in PLANNED_DUTY_2027_P_PER_LITRE.values()]
    return sum(steps) / 12.0 * (1.0 + ROAD_FUEL_VAT)


#: Calendar-2027 pump projection. No public forecaster projects UK pump
#: prices into 2027, so the duty-netted level of the latest observed week is
#: held for the year. A projection, not an observation.
PUMP_PROJECTION_MONTHS: tuple[str, ...] = tuple(f"2027-{m:02d}" for m in range(1, 13))

#: VAT on road fuel.
ROAD_FUEL_VAT: float = 0.20

#: The latest observed week, ``(week commencing, petrol, diesel)``, p/litre.
#: Months after the last observed one, including January and February 2027 in
#: the observed window, are held at this level rather than at the mean of the
#: last month, which lags it while prices are moving.
PUMP_LATEST_WEEK: tuple[str, float, float] = ("2026-12-21", 148.30, 181.70)


def _duty_adjustment(month: str) -> float:
    """Pump-price effect of duty changes since the base month, p/litre."""
    if not FUEL_DUTY_P_PER_LITRE:
        return 0.0
    base = FUEL_DUTY_P_PER_LITRE.get(PUMP_BASE_MONTH)
    now = FUEL_DUTY_P_PER_LITRE.get(month, base)
    if base is None or now is None:
        return 0.0
    return (now - base) * (1.0 + ROAD_FUEL_VAT)


def pump_change_by_month(months: tuple[str, ...]) -> dict[str, tuple[float, float]]:
    """Duty-netted proportional (petrol, diesel) change on the base month."""
    if not PUMP_MONTHLY_P_PER_LITRE:
        raise RuntimeError("observed pump series not loaded")
    base_petrol, base_diesel, _ = PUMP_MONTHLY_P_PER_LITRE[PUMP_BASE_MONTH]
    observed = sorted(PUMP_MONTHLY_P_PER_LITRE)
    out: dict[str, tuple[float, float]] = {}
    for month in months:
        key = month if month in PUMP_MONTHLY_P_PER_LITRE else None
        if key is None:
            if month < observed[0]:
                out[month] = (0.0, 0.0)
                continue
            key = observed[-1]
            _, petrol, diesel = PUMP_LATEST_WEEK
        else:
            petrol, diesel, _ = PUMP_MONTHLY_P_PER_LITRE[key]
        adj = _duty_adjustment(month if month in PUMP_MONTHLY_P_PER_LITRE else key)
        out[month] = (
            (petrol - adj) / base_petrol - 1.0,
            (diesel - adj) / base_diesel - 1.0,
        )
    return out


def pump_window_mean(months: tuple[str, ...]) -> tuple[float, float]:
    """Mean duty-netted (petrol, diesel) change over ``months``.

    An unweighted monthly mean: motor-fuel consumption has no strong
    seasonality, unlike heating fuel, so equal monthly weights are used.
    """
    by_month = pump_change_by_month(months)
    n = len(months)
    return (
        sum(v[0] for v in by_month.values()) / n,
        sum(v[1] for v in by_month.values()) / n,
    )


def pump_peak(months: tuple[str, ...]) -> tuple[float, float]:
    """Largest monthly duty-netted (petrol, diesel) change over ``months``."""
    by_month = pump_change_by_month(months)
    return (
        max(v[0] for v in by_month.values()),
        max(v[1] for v in by_month.values()),
    )


# ---------------------------------------------------------------------------
# Two-part tariff pass-through
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TwoPartShock:
    """The domestic shock for one fuel, split into its two tariff parts.

    A household's annual bill at pre-war prices is ``s = SC0 + u0 x kWh``.
    Scaling the whole bill by the change in a typical bill would charge the
    standing charge the unit-rate increase too, overstating the loss of a
    low user. Here ``kWh`` is recovered from ``s`` and the pre-war tariff, so
    the first-order cost is ``unit_change x (s - SC0) + standing_change_gbp``
    for a connected household (``s > 0``) and zero otherwise.

    Attributes
    ----------
    unit_change:
        Consumption-weighted mean proportional change in the unit rate.
    standing_change_gbp:
        Time-weighted mean change in the annual standing charge, £ (5% VAT).
    prewar_standing_gbp:
        Pre-war annual standing charge, £ (5% VAT).
    """

    unit_change: float
    standing_change_gbp: float
    prewar_standing_gbp: float


def _rates(r: CapRates, fuel: str) -> tuple[float, float]:
    """(unit p/kWh, standing p/day) for ``fuel`` restated at 5% VAT."""
    if fuel == "gas":
        unit, sc, vat = r.gas_unit_p, r.gas_standing_p_day, r.gas_vat
    else:
        unit, sc, vat = (
            r.electricity_unit_p,
            r.electricity_standing_p_day,
            r.electricity_vat,
        )
    k = (1.0 + DOMESTIC_ENERGY_VAT) / (1.0 + vat)
    return unit * k, sc * k


def two_part_shock(
    fuel: str,
    quarters: tuple[str, ...],
    consumption_weights: tuple[float, ...],
    months: tuple[str, ...],
    counterfactual: str = COUNTERFACTUAL_QUARTER,
) -> TwoPartShock:
    """Annualised two-part shock for ``fuel`` over the given quarters.

    Unit-rate changes are averaged with the fuel's seasonal consumption
    weights; standing-charge changes, which accrue per day, with each
    quarter's share of the window's months. Pre-war quarters contribute zero.
    """
    rates = all_cap_rates()
    base_unit, base_sc = _rates(rates[counterfactual], fuel)
    month_counts = [sum(1 for m in months if _quarter(m) == q) for q in quarters]
    total_w = float(sum(consumption_weights))
    total_m = float(sum(month_counts))
    unit = 0.0
    standing = 0.0
    for q, w, n in zip(quarters, consumption_weights, month_counts, strict=True):
        if q in PREWAR_QUARTERS:
            continue
        u, sc = _rates(rates[q], fuel)
        unit += (w / total_w) * (u / base_unit - 1.0)
        standing += (n / total_m) * (sc - base_sc) * DAYS_PER_YEAR / 100.0
    return TwoPartShock(
        unit_change=unit,
        standing_change_gbp=standing,
        prewar_standing_gbp=base_sc * DAYS_PER_YEAR / 100.0,
    )


def _quarter(month: str) -> str:
    year, m = month.split("-")
    return f"{year}Q{(int(m) - 1) // 3 + 1}"


def two_part_cost(spend, shock: TwoPartShock):
    """First-order annual cost for an array of pre-war annual spends, £."""
    import numpy as np  # noqa: PLC0415

    spend = np.asarray(spend, dtype=float)
    connected = spend > 0
    variable = np.clip(spend - shock.prewar_standing_gbp, 0.0, None)
    return np.where(
        connected,
        shock.unit_change * variable + shock.standing_change_gbp,
        0.0,
    )
