# Changelog

## v2.0.0 — Response to reviewers

The formulation (variables, constraints and objective) is unchanged; for the base parameters the model gives the same objective as v1.0.0 (base instance: COP 505,710,429.83 = USD 124,778.66).

### Fixed
- **`analisys_sensibi.py` — food bank capacity compounding across scenarios.** Each worker process reused one parsed JSON for all of its scenarios, and `update_parameters` scaled `food_bank_capacity` in place, so bank-capacity multipliers compounded from one scenario to the next and results depended on execution order (e.g. Z was non-monotone in β). `load_data_from_dict` now copies the dicts. All v1.0.0 sensitivity results must be regenerated; delete old `sensitivity_results/*.pkl` first.
- **`analisys_sensibi.py` — elasticities.** v1.0.0 compared each level's main-effect *mean* with the single base *point* Z0, which produced spurious non-zero elasticities and sign flips. Elasticity is now mean-vs-mean (`elasticity`); a one-at-a-time version from the base case is also exported (`elasticity_ofat`, with the matching Z in `main_effects.csv` → `objective_one_at_a_time`).
- **`Exp_3.py` — high β level.** It was 4 × base (= 1.48). With β ≥ 1 the net transport effect (β − 1)·c_trans is positive and the model outsources for the tax gain alone. It is now 0.95. Low and medium rows are unchanged.
- **`model_validation.py` — Validation 1 `total_donated`** counted indirect requirements twice (pickup + delivery); it now counts deliveries only.
- **MIP leftovers removed** (`MIPFocus`, `MIPGap`, `ObjBound`). The model is an LP: all decision variables are continuous.

### Added
- **Guards for β < 1** in `Exp_3.py` and `analisys_sensibi.py`.
- **β sanity check** in `analisys_sensibi.py`: verifies that Z is non-decreasing in β, in the main effect and in every combination of the other five parameters (report section 2b; violations to `beta_monotonicity_violations.csv`).
- **Labelled sensitivity outputs**: levels are multipliers of each base value; results, `main_effects.csv`, `elasticities.csv` and `two_way_interactions.csv` also carry the actual values, plots show `×multiplier (value)`, and capacities are reported in kg/day.
- **`analisys_sensibi.py --analyze-only`** rebuilds tables, plots and the report from the saved pickles without solving. The report is written as UTF-8.
- **Objective components export** (`compute_objective_components`, `export_components` in `model_final.py` and `model_validation.py`): the five components in COP and USD (COP 4,052.86 per USD), with a check that they add up to the objective, plus kg donated, wasted and outsourced and the donation rate.
- **`regenerar_figuras.py`**: regenerates the Exp_3 interaction figure and the sensitivity main-effects figure in USD from saved results, with value checks.
- **Instance folder**: every script reads the instances from `Instances/` next to the scripts.
- `requirements.txt`, `CITATION.cff`, `.zenodo.json`, `.gitignore`, this changelog; README corrected (script names, constructor usage, instance schema).

## v1.0.0 — 2026-08-03

Code behind the submitted thesis. DOI: [10.5281/zenodo.21782042](https://doi.org/10.5281/zenodo.21782042).
