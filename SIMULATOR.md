# PulseForge · Stage 6 Phase 4 · Simulation lab

Run `python -m stage6.dashboard` from the PulseForge folder. A fresh environment needs `python -m pip install -r requirements-dashboard.txt`. Open **Simulation lab → Machine monitor**. The Overview also links to it.

## Demo
- Start with Guided cycle. The first six samples establish a baseline. A cooling stress warning appears around T+14 s. The score drops again as the synthetic inputs recover.
- Select Speed surge to show an unusual observation without a high failure score. Choose Steady cutting for a quiet baseline.
- Each 45-tick scenario repeats. Each scheduled refresh advances one simulated second. UI reruns can advance one tick too. Pause freezes the display. Restart or a scenario change clears history and keeps the current pause setting.
- Each session keeps up to 90 readings and 15 changes, displaying the last five changes. No hardware, network feed, or persistent logging is involved.

## Evidence and limits
Two separate demo forests use the five derived AI4I features and y from stage6/results/phase2/xai_rf_shap_oof.csv (7,000 development rows). No SHAP values, saved scores, failure-type flags or row IDs are features. The 64-tree Random Forest uses all development rows. Isolation Forest uses only healthy development rows. The warning limit is 0.5. The anomaly limit is the 98th percentile of healthy training scores. Warning takes priority over Watch. These demonstration settings have no validated operating performance. The example trajectories are designed to show different responses. Scores describe the current generated inputs and provide no failure horizon or causal diagnosis.

The research metrics describe the offline experiments. They do not measure simulator performance.

## Optional rebuild and tests
The optional rebuild requires the original development export, which is excluded from the public branch. The bundled models are ready to use.
The bundled gzip JSON trees run with the Python standard library. To reproduce the export in a separate build environment with scikit-learn 1.8.0, pandas 2.2.3 and numpy 2.3.5, run `python -m stage6.build_demo_forests`. This replaces only the demo forest file and checks numerical agreement on all development rows. Agreement tests the export, not accuracy.
Run `python -m pytest tests/test_machine_monitor.py tests/test_stage6_dashboard.py` with dashboard dependencies and pytest installed.
