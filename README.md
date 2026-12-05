# Final figures handoff

This folder contains the code used to recreate the final control-task,
reaching-task, FM-UE correlation, and between-session figures.

The code is designed to run from the existing project root. The parent folder
must contain:

- `Data/`
- `Prepro/` with the preprocessed `*_con.pkl` and `*_rea.pkl` files
- `ExpStroke_data.csv`
- `ExpOC_data.csv`
- `RMT_kahori_paper.xlsx`

The scripts do not copy or modify the raw data. Outputs are written to:

`Prepro/plots/final_figures_20261203/`

The `final_figures/` subfolder contains the generated figures and companion
statistics files included with this handoff.

The `examples/` subfolder contains an example output from the selected-
trajectory script: `ID025_maximum_distance_trajectories.png` (with matching
SVG and point-level CSV files).

## Recommended run order

### 1. Install the Python environment

From the project root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r final_figures_handoff/requirements.txt
```

On Windows, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

### 2. If preprocessed files already exist

Run only the final-figure runner:

```bash
python final_figures_handoff/run_final_figures.py
```

This creates:

- `control/control_p_mep_oc_kruskal_differences.png`
- `control/control_p_mep_oc_kruskal_stats.png`
- `reaching/reaching_inside_box_y_and_pnp_2x2.png`
- `reaching/reaching_inside_box_y_and_pnp_2x2_stats.png`
- `fm_holm/fm_holm_correlations.png`
- `fm_holm/fm_holm_correlation_stats.png`
- `between_session/between_session_amd2_reaching_pnp_without_support.png`

CSV, SVG, and methods-note files are also generated where the individual
analysis functions provide them.

### Selected reaching trajectories

Use `scripts/plot_selected_reaching_trajectories.py` when making trajectory
examples for specified participants and sessions. Trial numbers are one-based
and should be supplied explicitly:

```bash
python final_figures_handoff/scripts/plot_selected_reaching_trajectories.py \
  --subject ID025 \
  --sessions S001 S002 S003 S004 \
  --trials 5 6 7 8 9 \
  --label maximum_distance
```

The script saves PNG, editable SVG, and point-level CSV files under
`Prepro/plots/reaching_v3/selected_trajectories/` unless `--output` is given.
It uses the stored preprocessed `C` trajectory and starts each trace at the
recorded movement onset. It does not assume that center-out and
maximum-distance trials use the same trial numbers.

### 3. If raw trajectory data have changed

Run the preprocessing script first from the project root:

```bash
python final_figures_handoff/scripts/prepro_all_v1.py
python final_figures_handoff/run_final_figures.py
```

Important: `prepro_all_v1.py` rebuilds the complete `Prepro/` directory and
removes its previous contents before writing new payloads. Keep a backup of
the existing `Prepro/` directory before running it.

## Analysis definitions

### Control task

- Publication panels: P-side MEP+ / MEP- / OC distributions.
- Metrics: AMD2, initial direction error, endpoint angular deviation, and SPARC.
- OC AMD2 uses leave-one-subject-out validation. For each OC participant, the
  target-specific FPCA/Mahalanobis reference is refit using the other OC
  participants before scoring the held-out participant.

### Reaching task

- Primary Y metric is inside-box depth: maximum `hand_z` after movement onset
  while raw `hand_y` remains within the box height criterion.
- P/NP ratios use the primary inside-box Y values.
- OC values use the dominant and non-dominant control measurements as defined
  in `plot_reaching_v3.py`.

### FM-UE correlations

- Metrics: control AMD2 and reaching P/NP without support.
- Correlations are Spearman correlations with paretic-side FM-UE.
- Holm correction is applied across the two correlation tests.

### Between-session figure

- Uses the same participants in both panels.
- Shows session 1 versus session 2 for control AMD2 and reaching P/NP without
  support.

## Code map

- `run_final_figures.py`: recommended entry point for the final figures.
- `scripts/plot_control_v4.py`: control-task metrics, AMD2, and control figure.
- `scripts/plot_reaching_v3.py`: reaching Y/P/NP analysis and figure.
- `scripts/plot_fm_holm_correlations.py`: FM-UE correlation figure and stats.
- `scripts/plot_between_session_amd2_reach_pnp_slide.py`: between-session slide.
- `scripts/plot_selected_reaching_trajectories.py`: selected-subject trajectory
  panels with PNG, SVG, and point-level CSV output.
- `scripts/prepro_all_v1.py`: optional raw-data preprocessing runner.
- `scripts/matlab_pipeline_conversion_v1.py`: preprocessing implementation used
  by `prepro_all_v1.py`.

## Notes for handoff

Run commands from the project root, not from inside `final_figures_handoff`.
The scripts use relative project paths for source data and `Prepro/` outputs.
The final-figure runner is the safest normal entry point because it generates
only the requested final outputs.
