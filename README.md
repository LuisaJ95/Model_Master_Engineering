# FoodDonationOptimizer

A Linear Programming (LP) model — a multi-period network-flow formulation with continuous decision variables (kg) — that maximizes the net benefit of donating surplus food to food banks, balancing tax incentives, transportation costs, and waste penalties across a multi-period planning horizon.

**Author**: Luisa Fernanda Jimenez Ramirez — Master's Degree in Engineering, Universidad de Antioquia.
Developed for the master's thesis *"Design of a Supply Chain for the Reduction of Perishable Food Waste through Food Donation under the Colombian Regulatory Framework."*

**Version 2.0.0** — revised code for the response to the thesis reviewers. See [CHANGELOG.md](CHANGELOG.md). Version 1.0.0 (the code behind the submitted thesis) remains archived at [10.5281/zenodo.21782042](https://doi.org/10.5281/zenodo.21782042).

---

## Problem Statement

Food companies (manufacturers, distributors, clients) hold surplus or near-expiry inventory that can either be donated to food banks or wasted. This model helps companies decide:

- **How much** to donate per period
- **Which route** to use — direct delivery or indirect pickup via a distribution center (CEDI)
- **Own fleet vs. outsourcing** for transportation
- **When** to deliver, respecting product expiration dates and food bank capacity

The objective is to **maximize net financial benefit**: tax deductions from donations minus transportation and outsourcing costs minus penalties for wasted food.

---

## Mathematical Model

### Sets
| Symbol | Description |
|--------|-------------|
| R_direct | Requirements with direct routes (Manufacturing / Distribution Centers → Food Bank) |
| R_indirect | Requirements with indirect routes (Client → CEDI → Food Bank) |
| T | Planning periods (days) |
| B | Food banks |
| P | Product types |

### Decision Variables (all continuous, kg)
| Variable | Description |
|----------|-------------|
| y_deliv[r, t] | Quantity delivered for requirement r on period t |
| x_out[r, t] | Quantity outsourced for requirement r on period t (direct routes only) |
| y_pickup[r, t] | Quantity picked up on an indirect route on period t |
| w[r] | Quantity wasted for requirement r |

### Objective Function

Maximize **Z = Tax Benefits (products + transport) − Fleet Costs − Outsourcing Costs − Waste Penalties**

$$Z = \beta_1 \cdot c_{prod} \cdot Q_{donated} + \beta_1 \cdot c_{trans} \cdot d \cdot (y_{deliv} + \alpha \cdot x_{out}) - c_{trans} \cdot d \cdot y_{deliv} - \alpha \cdot c_{trans} \cdot d \cdot x_{out} - \pi \cdot w$$

`d` is `distance` for direct routes and `dist_indirect` for indirect routes. Only the indirect delivery is costed; indirect pickups have no cost term. β is assumed to lie in [0, 1).

### Constraints
1. **Flow conservation (direct)** — all supply is delivered, outsourced, or wasted
2. **Flow conservation (indirect)** — same, for client-origin requirements (no outsourcing)
3. **Food bank capacity** — daily intake per bank cannot exceed its capacity
4. **Transportation capacity** — own-fleet usage per period (direct deliveries + indirect pickups + indirect deliveries) is bounded; outsourced quantity does not use fleet capacity
5. **Synchronization (indirect)** — pickup on day t equals delivery on day t+1

### Key Parameters
| Parameter | Symbol | Description |
|-----------|--------|-------------|
| Fiscal incentive rate | β₁ | Tax deduction fraction (0–1) |
| Waste penalty | π | Cost per kg of wasted food |
| Transport cost | c_trans | Cost per km·kg |
| Outsourcing multiplier | α | Ratio of outsourcing cost to own-fleet cost |
| Product value | c_prod | $/kg by product type |

---

## Repository Structure

```
├── model_final.py          # Core optimization model (FoodDonationOptimizer class), base instance
├── Inference_Model.py      # Batch analysis over 12 monthly instances
├── model_validation.py     # Scenario 1 (reduced infrastructure) + 12-scenario sensitivity
├── analisys_sensibi.py     # 5^6 = 15,625-scenario full factorial, ANOVA, elasticities, metamodel
├── Exp_1.py                # Experiment 1 — 2² factorial: c_trans × π
├── Exp_1.2.py              # Experiment 1.2 — 1-D sweep of c_trans with π fixed
├── Exp_2.py                # Experiment 2 — 3² factorial: fleet capacity × % indirect requirements
├── Exp_3.py                # Experiment 3 — 3×3 factorial: β × fleet capacity
├── regenerar_figuras.py    # Regenerates the USD figures from saved results (no solving)
├── Instances/              # Instance JSON files go here (not included, see below)
├── requirements.txt
├── CHANGELOG.md
└── CITATION.cff
```

There is no shared module: each script contains its own copy of the `FoodDonationOptimizer` class with the same core formulation (`Exp_2.py` imports it from `model_final.py`). Files use `# %%` cell markers, so they can also be run cell by cell in VS Code / Jupyter.

### Data Files (not included)
The instances are built from confidential company records and are not distributed. Every script reads them from the `Instances/` folder next to the scripts:
- `instance_distance_exp.json` — base instance
- `instance_distance_2024_08.json` … `instance_distance_2025_07.json` — 12 monthly instances (used by `Inference_Model.py`)

---

## Installation and Usage

Requires Python 3.10+ (tested with Python 3.12 and Gurobi 13.0) and a valid **Gurobi license**. Academic licenses are available free of charge at [gurobi.com](https://www.gurobi.com/academia/academic-program-and-licenses/).

```
pip install -r requirements.txt
```

Every script is standalone and is run from the repository root:

```
python model_final.py        # single instance -> solution.json, model.lp, base_case_components.csv/.xlsx
python Inference_Model.py    # 12 monthly instances -> multi_instance_results.csv, analysis_report.md, ...
python model_validation.py   # Scenario 1 + 12-scenario sensitivity -> scenario1_results.json, validation*_components
python Exp_1.py              # 2² factorial: c_trans × π
python Exp_1.2.py            # 1-D sweep of c_trans with fixed π
python Exp_2.py              # 3² factorial: fleet capacity × % indirect requirements
python Exp_3.py              # 3×3 factorial: β × fleet capacity -> resultados_experimento_factorial.xlsx
python analisys_sensibi.py   # full factorial with multiprocessing -> sensitivity_results/
python analisys_sensibi.py --analyze-only   # rebuild tables/plots/report from saved pickles
python regenerar_figuras.py  # needs the outputs of Exp_3.py, model_validation.py and analisys_sensibi.py
```

On Windows, if redirecting output to a file fails with `UnicodeEncodeError`, set `PYTHONIOENCODING=utf-8`.

Using the class directly (the constructor takes a started Gurobi environment):

```python
import gurobipy as gp
from model_final import FoodDonationOptimizer

with gp.Env(empty=True) as env:
    env.setParam('OutputFlag', 1)
    env.start()
    with FoodDonationOptimizer(env) as opt:          # the context manager disposes of the model
        opt.load_data_from_json('Instances/instance_distance_exp.json')
        opt.build_model()
        opt.optimize()
        opt.display_results()
        opt.export_solution('solution.json')
```

`analisys_sensibi.py` writes one pickle per batch to `sensitivity_results/` and reads every `results_*.pkl` in that folder, so delete old pickles before a new full run.

---

## Scripts

### `model_final.py` — Core Model
Contains the `FoodDonationOptimizer` class and solves the base instance. Also exports the five objective components in COP and USD (COP 4,052.86 per USD), checking that they add up to the objective.

### `Inference_Model.py` — Multi-Instance Analysis
Runs the optimizer on the 12 monthly instances and produces comparative statistics: `multi_instance_results.csv`, `multi_instance_summary.json`, `analysis_report.md`, `correlation_matrix.csv`, `insights_report.json`, `presentation_summary.csv/.xlsx`.

### `model_validation.py` — Validation & Scenario Testing
**Scenario 1 — insufficient infrastructure**: food bank capacity reduced to 10 %, fleet to 15 %, outsourcing cost 5×. **Sensitivity (12 runs)**: β, π and c_trans at low / standard / high levels. Outputs `scenario1_comparison.png`, `scenario1_results.json` and the objective components (`validation1_components`, `validation2_components`).

### `analisys_sensibi.py` — Full Factorial Sensitivity
Six parameters (β, π, c_trans, α, food bank capacity, fleet capacity) at five levels each (multipliers of the base value): 5⁶ = 15,625 scenarios solved in parallel (one Gurobi environment per worker, `Threads=1`). Produces main effects, two-way interactions, ANOVA, elasticities (mean-vs-mean and one-at-a-time from the base case), a polynomial metamodel and a β-monotonicity check. Results carry both multipliers and actual values.

### `Exp_1.py` — 2² Factorial Design
Transportation cost (0.1× and 3× base) × waste penalty (0.1× and 3× base): 4 runs. The model is a deterministic LP, so there are no replicates; results are reported as point values, effects and elasticities.

### `Exp_1.2.py` — Transport Cost Sweep
One-dimensional sweep of c_trans with π held fixed.

### `Exp_2.py` — 3² Factorial Design
Fleet capacity (5,000 / 10,000 / 15,000 kg/day) × % of client requirements routed indirectly (20 / 50 / 80 %), 3 replicates = 27 runs. Each replicate uses a different random seed to choose which clients go indirect.

### `Exp_3.py` — 3×3 Factorial Design
Tax incentive β (0.037 / 0.37 / 0.95) × fleet capacity (800 / 8,000 / 32,000 kg/day): 9 runs. Results are reported as point values, η² (descriptive) and elasticities, with interaction plots.

### `regenerar_figuras.py` — Figures in USD
Regenerates `graficos_interaccion.png` (Exp_3) and `sensitivity_results/main_effects_plot.png` from saved results, in USD thousands, and checks the values before saving.

---

## Instance Data Format

```json
{
  "requirements": [
    {
      "id": "req_001",
      "origin": "Plant_A",
      "destination": "FoodBank_1",
      "origin_type": "Manufacturing",
      "product": "canned_goods",
      "quantity": 500,
      "release_date": 1,
      "expiration_date": 5,
      "distance": 12.3,
      "dist_indirect": 18.7
    }
  ],
  "planning_horizon": {"start_period": 1, "end_period": 30},
  "sets": {"food_banks": ["FoodBank_1"], "products": ["canned_goods"]},
  "parameters": {
    "beta_1": 0.37,
    "pi_penalty": 50,
    "c_trans": 1.38,
    "alpha_outsource": 1.2,
    "product_costs": {"canned_goods": 1200},
    "food_bank_capacity": {"FoodBank_1": 2000},
    "transport_capacity_per_period": 8000
  }
}
```

`origin_type` determines the route: `Manufacturing` and `DistributionCenter` use direct routes (delivered on days `[release, expiration]`, own fleet or outsourced); any other value (`Client`) uses the indirect two-day route through a CEDI (pickup on `t`, delivery on `t+1`, own fleet only). `transport_capacity_per_period` is a single value applied to every period.

---

## Metrics Reported

| Metric | Description |
|--------|-------------|
| Objective value | Net financial benefit (COP; USD at 4,052.86 COP/USD where noted) |
| Objective components | Tax benefit (products, transport), own-fleet cost, outsourcing cost, waste penalty |
| Total donated | kg delivered to food banks |
| Total wasted | kg that could not be donated |
| Total outsourced | kg moved via third-party fleet |
| Donation rate | donated / available (%) |
| Waste rate | wasted / available (%) |
| Fleet utilization | own-fleet usage vs. capacity (%) |
| Cost per kg donated | efficiency metric |
| Solve time | Gurobi wall-clock time (s) |

---

## How to Cite

Please cite the archived software on Zenodo. The concept DOI [10.5281/zenodo.21782041](https://doi.org/10.5281/zenodo.21782041) always resolves to the latest version; each version also has its own DOI (see the Zenodo record). Citation metadata is in [CITATION.cff](CITATION.cff).

## License

Released under the Creative Commons Attribution 4.0 International license (CC BY 4.0), the same license as the Zenodo record.
