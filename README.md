# TIØ4550 – Tradable sea-lice emission quotas

Code for the numerical model in the project thesis on tradable sea-lice emission quotas in Norwegian salmon aquaculture (TIØ4550, NTNU, autumn 2026).

The model compares three regulatory designs for three salmon farming sites:

1. **Individual compliance** – each site must stay within its own quotas, no trading.
2. **Emission quota trading** – one quota covers one emission unit at any site (emission cap 24).
3. **Exposure allowance trading** – one allowance covers one unit of weighted exposure (exposure cap 48).

Each design is evaluated under three scenarios for the exposure weights. All numbers are hypothetical. The notation follows Chapter 4 of the thesis.

## Running the model

```bash
pip install -r requirements.txt
python sea_lice_model.py
```
