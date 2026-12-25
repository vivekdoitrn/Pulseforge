# PulseForge | Machine health and tool wear

[Open PulseForge](https://pulseforgesystems.tech) · [Research code and tests](https://github.com/vivekdoitrn/Pulseforge/tree/research) · [Final report](https://github.com/vivekdoitrn/Pulseforge/blob/research/reports/Final_Report.pdf)

PulseForge explores two questions. Can sensor readings identify a machine failure? Can milling signals distinguish a worn cutting tool from a healthy one?

Start with **Machine monitor** to try a simulated milling cycle. It generates readings and uses separate demo models. No equipment is connected. The AI4I and NASA pages show saved experiments, including model comparisons, explanations and robustness checks.

## Results

| Task | Evaluation | Random Forest PR-AUC | Comparison |
|---|---|---:|---|
| AI4I synthetic machine failure | Nested 5-fold validation on 7,000 development rows | 0.871 | Best individual anomaly detector (RRCF) 0.586 |
| NASA tool wear ≥ 0.3 mm | 146 labelled runs, holding out one of 16 cases at a time | 0.919 | Run number alone 0.810 |

These scores measure different tasks. AI4I gains depend on synthetic failure rules. On NASA Milling, run order alone was a strong predictor. Neither experiment measures how far in advance a failure can be predicted.

## Repository layout

`main` keeps the Streamlit app, demo models and saved dashboard data together for deployment on Azure. The [research branch](https://github.com/vivekdoitrn/Pulseforge/tree/research) includes the experimental pipeline, figures, tests and reports. See its README for data sources and reproduction limits.

## Run locally

Use Python 3.12 from the repository root.

```bash
python -m pip install -r requirements.txt
python -m streamlit run stage6/dashboard/app.py
```

## Streamlit Community Cloud
Use this folder's contents as the repository root. Include the hidden .streamlit/config.toml for dark mode and video. Set the entrypoint to `stage6/dashboard/app.py` and choose Python 3.12.

## Credits
- Based on [Predictive-Maint-Pump](https://github.com/nimicWh/Predictive-Maint-Pump) by WillyC (nimicWh). See LICENSE.
- Derived results from [AI4I 2020](https://doi.org/10.24432/C5HS5C), UCI Machine Learning Repository, CC BY 4.0.
- NASA Milling by A. Agogino and K. Goebel (2007), BEST Lab, UC Berkeley, NASA Ames Prognostics Data Repository.
- [Manufacturing by Distill](https://www.pexels.com/video/manufacturing-852341/) under the Pexels License. See stage6/dashboard/assets/ATTRIBUTION.md.
