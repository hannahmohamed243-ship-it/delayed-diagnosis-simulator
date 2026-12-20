# Delayed Diagnosis Simulator

An interactive Streamlit teaching app that generates synthetic cervical-cancer diagnosis data and compares late-stage diagnosis risk across deprivation quintiles and ethnic groups.

> The dataset and probabilities are simulated assumptions. This app is not intended for clinical decision-making or real-patient research.

## Run locally

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Project files

- `app.py`: Streamlit interface
- `cervical_sim.py`: synthetic data generator and epidemiological summaries
- `requirements.txt`: Python dependencies