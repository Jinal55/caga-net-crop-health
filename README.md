# Fieldnotes crop health dashboard

A local research dashboard for exploring `agriculture_cleaned.csv` and climate what-if sensitivity.

## Run locally

From the project directory, run:

```powershell
python server.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). The server binds to localhost only. Python 3.10+ and the installed `pandas`, `numpy`, and `scikit-learn` packages are required. Set `DASHBOARD_PORT` to choose another port. Set `AGRICULTURE_DATA` to use a different CSV explicitly.

The app loads the relevant columns from the CSV and fits three bootstrapped HistGradientBoosting health classifiers plus a yield regressor in memory on startup. It does not write model artifacts. The server binds to `127.0.0.1`; set `DASHBOARD_PORT` to change the port.

## Included

- Crop/stage filters, observed health and yield summaries, a follow-up queue, and paginated field records.
- Rule-based pesticide-category review for unhealthy records using pest damage, pest hotspots, weed coverage, crop-stress, and health label. The dashboard does not recommend brand names or dosage and does not replace local agronomic guidance.
- Filtered CSV download includes every original cleaned-data column plus stress indices and pesticide recommendation/reason/safety fields.
- Follow-up rows are the dataset's observed unhealthy labels, sorted by a review score built from crop-stress reading (35%), pest-damage reading (30%), low soil moisture (20%), and low NDVI (15%). Reading cues flag values around the dataset's lower or upper quartiles; they are prompts to verify conditions, not diagnoses or treatment advice.
- CSV download with notebook-style engineered agro-climatic indices.
- Temperature and rainfall what-if controls. The app modifies the selected weather inputs and recomputes VPD, crop-specific thermal deviation, De Martonne aridity, and water-heat stress before the local health models run.
- Crop-wise health probability and yield comparisons, plus the standard deviation across three bootstrapped model predictions.

## Research limitations

The notebook's trained CAGA-Net, attention weights, boosting stacker, and MC-Dropout outputs are not present in this workspace. The dashboard therefore trains a local boosting reference baseline; its ensemble spread is **not MC-Dropout uncertainty**. Scenario results are sensitivity analyses on cross-sectional rows, not forecasts. The notebook's crop-optimum temperature bands are approximate assumptions and should be validated against cited agronomic sources before scientific interpretation.
