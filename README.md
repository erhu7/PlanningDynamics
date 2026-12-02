# Hu and Wallis (2026)

```
PlanningDynamics/        analysis package
figures/                 main figures (fig1.ipynb to fig5.ipynb)
supplementary_figures/   supplemental figures
data/                    data (not included)
```

## Installation

Python ≥ 3.9:

```bash
git clone https://github.com/erhu7/PlanningDynamics.git
cd PlanningDynamics
conda create -n HuWallis2026 python=3.9
conda activate HuWallis2026
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or the build for your hardware (pytorch.org)
pip install -e ".[notebooks]"
```

## Data

The NWB recordings are available from wallis@berkeley.edu. The code reads them from `data/`:

```
data/
  bart/, london/                  NWB files for subjects B and L
  covert_states_dict.pkl          covert planning states (Fig. 5, Supp. Figs. 12–15)
  covert_state_tables/            per-neuron covert states (Fig. 5b, c)
  matched_choice_states.csv.gz    matched choice states (Fig. 5d, Supp. Figs. 13, 14e)
  bootstrapped_posteriors/        decoder posteriors (Fig. 3a, 5a, 5d, 5e)
```

To use another location, `export HUWALLIS_DATA_DIR=/path/to/data` or `ln -s /path/to/data data`.

### Cached results

Slow analyses are cached (not included). Notebooks load these files and recompute them with `GLOBAL_REFIT = True`;
files under `data/` are also computed when missing.

| File | Used by |
|---|---|
| `decoding_accuracy_*_all_steps.pkl` | Supp. Fig. 7 |
| `nature_revisions/value_regression_results_300v300.pkl` | Supp. Fig. 8 |
| `data/covert_state_cache/` (~0.5 GB, a few minutes per session) | Fig. 5b, c |
| `data/results/conditional_value.pkl` | Fig. 5d, Supp. Fig. 13 |
| `data/results/covert_value_decoding.pkl` | Fig. 5g, Supp. Fig. 15 |
| `data/LONO_posteriors/` (only to recompute `covert_state_tables/`; very slow) | Fig. 5b, c |

## Running the notebooks

Run from the repository root. Supplemental notebooks set this themselves; for `figures/`, start Jupyter from the root
(VS Code: `"jupyter.notebookFileRoot": "${workspaceFolder}"`).


