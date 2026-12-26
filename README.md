# uk-impact-iran-conflict-paper

**Distributional Incidence of the 2026 UK Energy Price Shock and the Policy Response.**

Replication package for the paper. It estimates how the rise in UK gas,
electricity and motor-fuel prices that followed the outbreak of conflict
involving Iran in February 2026 falls across households in calendar 2027, in
pounds and as a share of income, and how far the Government's Autumn Budget 2026
package and five alternative designs offset it.

## Method

| Step | What happens | Where |
|---|---|---|
| 1. Prices | Published Ofgem caps to January-March 2027, published forecasts for the rest of 2027, and DESNZ weekly pump prices, against the April-June 2026 cap held flat and February 2026 pump prices | `uk_iran_conflict/observed.py` |
| 2. Incidence | First-order cost change (quantity x price change) with a two-part domestic tariff, by household | `uk_iran_conflict/incidence.py` |
| 3. Policies | The enacted package and five alternatives, at their proposed scale and scaled to the enacted package's cost | `uk_iran_conflict/policies.py` |
| 4. Robustness | Cap paths, pump paths, periods, ONS rescaling, income concepts, demand response | `analysis/run_variants.py`, `analysis/run_sensitivity.py` |

The central specification is `results/projected_2027/`. The observed window, March
2026 to February 2027, in which every price is a published one, is
`results/realised_2026/`. An earlier version of the paper solved the cap path from
wholesale prices (`uk_iran_conflict/scenarios.py`); it is kept as the structural
specification in the appendix.

Shares of income use equivalised net income after housing costs, and households
are ranked into person-weighted deciles on the same concept. The shock is applied
to household spending rather than through a parameter reform, because PolicyEngine
UK has no price channel.

### Microdata

PolicyEngine UK 3.5.0 on the Microcosm UK 2024-25 national build, whose base survey
is the Family Resources Survey 2024-25. Consumption is imputed from the Living
Costs and Food Survey. The 2027 estimates apply 2027 prices to the model's 2026-27
population and incomes. The finest geography used is region.

## Repository layout

```
uk_iran_conflict/          importable package
  observed.py              published caps, cap forecasts and pump prices
  scenarios.py             macro scenarios + price-path arithmetic (no microdata)
  reforms.py               retail/pump factors and cap levels (pure functions)
  incidence.py             first-order incidence; decile, intra-decile, region tables
  policies.py              the policy instruments and the scorecard metrics
  elasticity.py            appendix demand-response module (not the main spec)

analysis/                  scripts producing results/ and paper inputs
  run_incidence.py         baseline, shock and policy scoring        -> results/<scenario>/
  run_variants.py          the robustness specifications              -> results/robustness/
  run_2027.py              the central calendar-2027 runs             -> results/projected_2027*/
  run_combinations.py      the two combination specifications         -> results/robustness/
  run_sensitivity.py       the sweeps                                 -> results/sensitivity/
  run_grid.py              the gas-oil scenario grid                  -> results/grid/
  emit_cesifo_values.py    results/ -> paper/values_cesifo.tex and tables/tab_cesifo_*.tex
  emit_tex_values.py       results/ -> paper/values_generated.tex (structural version)
  emit_tables.py           results/ -> paper/tables/*.tex
  figures.py               results/ (+ microdata for 3 of them) -> results/figures/
  figures_sensitivity.py   results/sensitivity/ -> results/figures/  (no microdata)
  figures_grid.py          results/grid/ -> results/figures/         (no microdata)
  figstyle.py              shared matplotlib style

results/                   canonical JSON/CSV artifacts, committed (aggregates only)
paper/                     main.tex + sections/ + tables/ + references.bib
tests/                     pytest; runs with no microdata and no token
docs/                      briefs, validation, referee reports, fix list
```

Every headline number enters the prose as a macro from
`paper/values_cesifo.tex`, emitted by `analysis/emit_cesifo_values.py` from
`results/`. Table bodies are emitted the same way into `paper/tables/`.

## Reproducing this paper

There is an access boundary, and it matters for what you can check.

### Without credentials — the results → tables → PDF chain

Everything from the committed `results/` tree onward reproduces with no token
and no microdata, and is **byte-reproducible**: re-running the emitters over the
committed results regenerates `paper/values_cesifo.tex` and `paper/tables/*.tex`
identically, and the PDF rebuilds from them.

```bash
uv sync
uv run python -m pytest tests/            # full suite, no token needed
uv run python analysis/emit_cesifo_values.py # results/ -> paper/values_cesifo.tex
uv run python analysis/emit_tables.py     # results/ -> paper/tables/*.tex
uv run python analysis/figures_sensitivity.py
uv run python analysis/figures_grid.py
cd paper && tectonic main.tex             # or latexmk -pdf main.tex
```

This lets a reader verify that every number in the manuscript traces to a
committed JSON/CSV artifact, and that no number was hand-transcribed. It does
**not** verify the microsimulation that produced those artifacts.

### With credentials — regenerating the results tree

```bash
cp .env.example .env                      # then paste your own token into .env
uv run python analysis/run_all.py         # all six scripts below, one data load
uv run python analysis/run_incidence.py   # baseline, shock, policies -> results/
uv run python analysis/run_variants.py    # robustness specifications
uv run python analysis/run_combinations.py
uv run python analysis/run_sensitivity.py
uv run python analysis/run_grid.py
uv run python analysis/run_2027.py        # central calendar-2027 runs
uv run python analysis/figures.py         # 3 of 14 figures need the microdata
```

These scripts download a **pinned revision** of the dataset, so the run is
reproducible for anyone holding access.

### Data access

The PolicyEngine UK enhanced microdata sit in a **private Hugging Face dataset**
(`policyengine/populace-uk-private`, at the file and revision
pinned in `analysis/run_incidence.py`) under a licence that does not permit
redistribution. Access is granted by PolicyEngine; a read-scoped user access
token for an account with that grant is required. Put it in `.env` as
`HUGGING_FACE_TOKEN` — see `.env.example`. **`.env` is gitignored and no token is
distributed with this repository.** Microdata are never committed. The
aggregates in `results/` are committed, which is what makes the credential-free
chain above possible.

## What CI covers — and what it does not

CI (`.github/workflows/ci.yaml`) runs ruff lint, ruff format check, and the full
pytest suite on every push and pull request. **CI has no Hugging Face token and
no microdata, by design** — the dataset is not redistributable, so it cannot be
placed in a public runner.

Concretely, a green badge means:

- **Covered.** Scenario construction and price-path arithmetic; retail, pump and
  cap-level factors; the elasticity module's welfare bounds; the grid and sweep
  logic; the policy instruments and every scorecard metric; and the incidence
  arithmetic — all exercised on **synthetic fixtures** constructed in the tests.
- **Not covered.** Any execution against the real PolicyEngine UK microdata. No
  test loads the dataset, so nothing in CI validates the imputation quality, the
  weighting, the household-level cuts, or the committed contents of `results/`.
  The suite completes in well under a second, which is the tell.

Read the badge as "the arithmetic is consistent and the code runs", not as "the
pipeline has been validated against data". The data-side validation is a
separate, manual exercise and is written up in `docs/VALIDATION.md`.

## Documentation

| File | What it is |
|---|---|
| `docs/FIXES.md` | The authoritative fix list and the two decisions (D1, D2) the results hang on. **Referenced by code docstrings** — labels are stable. |
| `docs/VALIDATION.md` | Adversarial check of the results against ONS, DfT, DWP and the literature. **Referenced by code docstrings** — check numbers are stable. |
| `docs/REFEREE_REPORTS.md`, `docs/REFEREE_ROUND2.md` | The referee reports as received. Historical record, not edited. |
| `docs/FINDINGS.md` | The first full run. **Superseded** — kept as an audit trail; see the banner at its top. |
| `docs/RESEARCH_BRIEF.md` | The original scoping brief. **Superseded in part** — see the banner at its top. |
| `docs/PRIOR_WORK_ENERGY.md`, `docs/PRIOR_WORK_IRAN.md` | Literature scoping notes. |

## Known limitations

Stated in full in `paper/sections/methodology.tex`; the short list:

- **No general equilibrium.** Static, use-side only. Känzig (2023): poorer
  households lose mainly through income/employment, and GE/indirect effects are
  ~2/3 of the response. Goulder et al. (2019): use-side regressive, source-side
  progressive. Read every headline number as a **lower bound on total household
  incidence** and an upper bound on the use-side channel.
- **No consumption elasticity or pass-through module** in PolicyEngine UK
  (open issue #1114). Main spec is zero-elasticity by construction. No price
  block exists at all — CPI/CPIH/RPI are uprating indices only.
- **Baseline VAT is not in net income.** `household_tax` includes `vat_change`,
  not `vat`, so only VAT *reforms* move the distribution, while fuel duty and
  carbon tax enter at level — the treatment across indirect taxes is
  inconsistent.
- **VAT rests on a 0.38 coverage grossing factor** (following IFS TAXBEN) plus a
  4-predictor ETB imputation; unvalidated, open issue #352.
- **Missing duties**: alcohol, tobacco, APD, IPT, VED all absent.
- **Static, no lifecycle** — no borrowing, no savings drawdown, and no arrears,
  which is the most visible real-world form of the 2026 shock.
- **WAS round 7 (2018–20)** wealth vintage, predating the entire rate cycle.
  Take-up is a scalar.
- **Motor fuel is over-imputed at the bottom of the distribution** and domestic
  energy under-imputed overall, relative to ONS Family Spending. Both are
  quantified in `docs/VALIDATION.md` Checks 2 and 3 and carried as explicit
  robustness specifications.
- **No geography below region.** No constituency weight matrix exists in this
  data release and `local_authority` is degenerate. Region (12) is the floor.
- **No well-cited UK estimate of cap-era wholesale→retail pass-through exists**,
  so φ and ℓ are calibrated from the published cap structure rather than
  estimated. Sensitivity is reported in the appendix.

## Key references

- Levell, O'Connell & Smith (2025), IFS WP W25/55 / CEPR DP19939 (cond. acc. *JPE*) — the optimum includes a strictly positive price subsidy.
- Känzig (2023), NBER WP 31221 — the GE caveat.
- Fetzer, Gazze & Bishop (2024), *Economic Policy* 39(120) — affluent areas lose more in £.
- Cronin, Fullerton & Sexton (2019), *JAERE*; Sallee (2019), NBER WP 25831; Douenne (2020), *Energy Journal* — horizontal losers.
- Goulder, Hafstead, Kim & Long (2019), *JPubE*; Ohlendorf et al. (2021), *ERE*.
- Deaton & Muellbauer (1980); Banks, Blundell & Lewbel (1997).
- Caldara & Iacoviello (2022), *AER*; Caldara, Conlisk, Iacoviello & Penn (2025).
- NIESR Spring/Summer 2026 Outlook; JRF (Apr 2026); Resolution Foundation (Apr 2026); IPPR (Apr 2026); Cornwall Insight (Aug 2026); Ofgem cap announcement, 26 Aug 2026.
