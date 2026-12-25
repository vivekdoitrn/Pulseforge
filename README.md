# PulseForge | Predictive maintenance research

[Live dashboard](https://pulseforgesystems.tech) · [Deployment branch](https://github.com/vivekdoitrn/Pulseforge/tree/main) · [Reports](reports/README.md) · [Simulator guide](SIMULATOR.md)

PulseForge compares Random Forest with three anomaly detectors (Isolation Forest, Extended Isolation Forest and Robust Random Cut Forest). The two studies ask different questions and use separate evaluation protocols.

| Study | Validation | Main finding |
|---|---|---|
| AI4I 2020 · machine failure | Nested 5-fold validation on 7,000 development rows with 237 failures | Random Forest achieved 0.871 PR-AUC. The strongest standalone anomaly detector, RRCF, scored 0.586. |
| NASA Milling · tool wear | 146 labelled runs, holding out one of 16 cases at a time | At 0.3 mm flank wear, Random Forest achieved 0.919 PR-AUC. Run number alone scored 0.810 and the worn fraction was 0.479. |

AI4I is synthetic. Engineered features reflect its failure rules, and the best model on clean inputs lost performance under sensor faults. NASA Milling uses laboratory measurements. Its small number of cases and strong run-order baseline limit generalisation. Neither study establishes how far in advance a failure can be predicted.

## Run the dashboard

Use a fresh Python environment. From a terminal, run

```bash
git clone --single-branch --branch research https://github.com/vivekdoitrn/Pulseforge.git PulseForge-research
cd PulseForge-research
python -m pip install -r requirements-dashboard.txt
python -m stage6.dashboard
```

Open [localhost:8501](http://localhost:8501). Try **Machine monitor → Guided cycle** to see the response to a simulated cooling problem. This demonstration uses generated readings and separate demo models. No equipment is connected. The research pages read saved results.

## Check the dashboard

```bash
python -m pip install pytest
python -m pytest -q tests/test_machine_monitor.py tests/test_stage6_dashboard.py
```

**Keep the AI4I test set locked.** The 3,000 test rows were evaluated in Stages 4 and 5. Their aggregate results are historical. Use development cross-validation for model comparisons. The original pipeline, legacy dashboard and some older test fixtures can access the locked data. Avoid running them or the unrestricted test suite.

## Code map

| Location | Purpose |
|---|---|
| [src](src) and [run_pipeline.py](run_pipeline.py) | Preprocessing, features and original model pipeline |
| [stage3](stage3) | Data audit and baseline analysis |
| [stage4](stage4) | Hyperparameter search, stability and calibration |
| [stage5](stage5) | Derived features and detector comparisons |
| [stage6](stage6) | Ensembles, thresholds, SHAP explanations and robustness |
| [stage6/phase3](stage6/phase3) | Separate AI4I tool-wear and NASA Milling investigations |
| [stage6/dashboard](stage6/dashboard) | Streamlit interface and simulator |
| [tests](tests) | Unit tests and integration checks |

## Reproduction limits

This branch contains the research source, tests, reports and the data needed to run the dashboard. The private experiment archive also contains intermediate outputs. Raw data, historical integrity manifests, search logs, training caches and row-level locked predictions are excluded from this branch. The original report builders and training scripts may require those files. The simulator runs with the bundled model export.

For research dependencies see [requirements.txt](requirements.txt) and [requirements-reports.txt](requirements-reports.txt). Install them in a separate environment. The dashboard requires neither raw dataset.

- [AI4I 2020](https://doi.org/10.24432/C5HS5C), UCI Machine Learning Repository, CC BY 4.0. The pipeline expects `dataset/dataset_ai4.csv`. Preserve the original row order.
- NASA Milling, A. Agogino and K. Goebel (2007), BEST Lab, UC Berkeley, NASA Ames Prognostics Data Repository. See the [archive checksum](stage6/data/nasa_milling/mill_zip.sha256). Of 167 runs, 21 have no wear measurement. Case 12 run 1 also has a different signal length and is excluded. Missing wear labels were never filled in.

## Credits

Based on [Predictive-Maint-Pump](https://github.com/nimicWh/Predictive-Maint-Pump) by WillyC (nimicWh), under the [MIT licence](LICENSE). The illustrative [manufacturing footage](https://www.pexels.com/video/manufacturing-852341/) is by Distill under the Pexels License. See [asset credits](stage6/dashboard/assets/ATTRIBUTION.md).
