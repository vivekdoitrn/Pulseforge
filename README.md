# PulseForge | Machine health and tool wear

Run the **Machine monitor** for a simulated milling cycle with Random Forest and Isolation Forest scores. The research pages explore saved AI4I failure classification and NASA tool-wear experiments. The simulator uses separate demo models trained on development data. No equipment is connected.

## Run
Use Python 3.12. Install with `python -m pip install -r requirements.txt` and launch from the repository root with `python -m streamlit run stage6/dashboard/app.py`.

## Streamlit Community Cloud
Use this folder's contents as the repository root. Include the hidden .streamlit/config.toml for dark mode and video. Set the entrypoint to `stage6/dashboard/app.py` and choose Python 3.12.

## Credits
- Based on [Predictive-Maint-Pump](https://github.com/nimicWh/Predictive-Maint-Pump) by WillyC (nimicWh). See LICENSE.
- Derived results from [AI4I 2020](https://doi.org/10.24432/C5HS5C), UCI Machine Learning Repository, CC BY 4.0.
- NASA Milling by A. Agogino and K. Goebel (2007), BEST Lab, UC Berkeley, NASA Ames Prognostics Data Repository.
- [Manufacturing by Distill](https://www.pexels.com/video/manufacturing-852341/) under the Pexels License. See stage6/dashboard/assets/ATTRIBUTION.md.
