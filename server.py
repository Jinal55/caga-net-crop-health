"""Local crop-health dashboard backed by agriculture_cleaned.csv."""

from __future__ import annotations

import json
import logging
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor


ROOT = Path(__file__).resolve().parent
DATA_PATH = Path(os.environ.get("AGRICULTURE_DATA", ROOT / "agriculture_cleaned.csv"))
if not DATA_PATH.is_absolute():
    DATA_PATH = ROOT / DATA_PATH
STATIC_PATH = ROOT / "static"
HOST = "127.0.0.1"
PORT = int(os.environ.get("DASHBOARD_PORT", "8000"))
SEED = 42

CROPS = ("Wheat", "Maize", "Rice")
OPT_TEMP = {"Wheat": (12, 25), "Maize": (18, 32), "Rice": (22, 32)}
GROUPS = {
    "climate": [
        "Temperature", "Humidity", "Rainfall", "Wind_Speed", "VPD",
        "Thermal_Deviation", "Aridity_Index", "Water_Heat_Stress",
    ],
    "soil": [
        "Soil_Moisture", "Soil_pH", "Organic_Matter", "Elevation_Data",
        "Water_Flow", "Soil_pH_Deviation",
    ],
    "vegetation": [
        "NDVI", "SAVI", "Chlorophyll_Content", "Leaf_Area_Index",
        "Canopy_Coverage", "Veg_Index_Gap", "Chl_per_LAI",
    ],
    "biotic": [
        "Crop_Stress_Indicator", "Pest_Hotspots", "Pest_Damage",
        "Weed_Coverage", "Biotic_Pressure",
    ],
}
RAW_COLUMNS = tuple(dict.fromkeys(
    [column for columns in GROUPS.values() for column in columns if column not in {
        "VPD", "Thermal_Deviation", "Aridity_Index", "Water_Heat_Stress",
        "Soil_pH_Deviation", "Veg_Index_Gap", "Chl_per_LAI", "Biotic_Pressure",
    }]
    + ["Crop_Type", "Crop_Growth_Stage", "Expected_Yield", "Crop_Health_Label"]
))
FEATURE_COLUMNS = [c for cols in GROUPS.values() for c in cols]
MODEL_COLUMNS = FEATURE_COLUMNS + ["Crop_Type", "Crop_Growth_Stage"]
ENSEMBLE_SIZE = 3
PREDICTION_SAMPLE_SIZE = 6000

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOGGER = logging.getLogger("crop-dashboard")


def add_stress_indices(frame: pd.DataFrame) -> pd.DataFrame:
    """Recalculate the same crop-specific indices used by the research notebook."""
    data = frame.copy()
    temperature = data["Temperature"]
    humidity = data["Humidity"]
    saturation_pressure = 0.6108 * np.exp(17.27 * temperature / (temperature + 237.3))
    data["VPD"] = saturation_pressure * (1 - humidity / 100)

    lower = data["Crop_Type"].map({crop: band[0] for crop, band in OPT_TEMP.items()})
    upper = data["Crop_Type"].map({crop: band[1] for crop, band in OPT_TEMP.items()})
    data["Thermal_Deviation"] = np.where(
        temperature > upper,
        temperature - upper,
        np.where(temperature < lower, lower - temperature, 0.0),
    )
    data["Aridity_Index"] = data["Rainfall"] / (temperature.clip(lower=-9) + 10)
    data["Water_Heat_Stress"] = data["Thermal_Deviation"] * (
        1 - data["Soil_Moisture"].clip(0, 40) / 40
    )
    data["Soil_pH_Deviation"] = (data["Soil_pH"] - 6.5).abs()
    data["Veg_Index_Gap"] = data["NDVI"] - data["SAVI"]
    data["Chl_per_LAI"] = data["Chlorophyll_Content"] / (data["Leaf_Area_Index"] + 1e-3)
    data["Biotic_Pressure"] = (
        data["Pest_Damage"] / 100 + data["Weed_Coverage"] / 10 + data["Pest_Hotspots"]
    ) / 3
    return data


def make_model_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    encoded = pd.get_dummies(
        frame[MODEL_COLUMNS],
        columns=["Crop_Type", "Crop_Growth_Stage"],
        dtype=float,
    )
    return encoded.reindex(columns=MODEL_FEATURES, fill_value=0)


def _json_number(value: object, digits: int = 3) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return round(number, digits) if np.isfinite(number) else None


def _fit_models() -> tuple[pd.DataFrame, list[HistGradientBoostingClassifier], HistGradientBoostingRegressor]:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    data = pd.read_csv(DATA_PATH, usecols=list(RAW_COLUMNS))
    data = data.dropna(subset=list(RAW_COLUMNS)).copy()
    data["Crop_Type"] = data["Crop_Type"].astype(str).str.strip().str.title()
    data["Crop_Health_Label"] = pd.to_numeric(data["Crop_Health_Label"], errors="coerce")
    data["Expected_Yield"] = pd.to_numeric(data["Expected_Yield"], errors="coerce")
    data = data[data["Crop_Type"].isin(CROPS) & data["Crop_Health_Label"].isin([0, 1])]
    data = data.replace([np.inf, -np.inf], np.nan).dropna(subset=list(RAW_COLUMNS))
    data = add_stress_indices(data)
    global MODEL_FEATURES
    encoded = pd.get_dummies(
        data[MODEL_COLUMNS],
        columns=["Crop_Type", "Crop_Growth_Stage"],
        dtype=float,
    )
    MODEL_FEATURES = encoded.columns.tolist()
    matrix = encoded.to_numpy(dtype=np.float32)
    labels = data["Crop_Health_Label"].to_numpy(dtype=np.int8)
    yields = data["Expected_Yield"].to_numpy(dtype=np.float32)

    rng = np.random.default_rng(SEED)
    models = []
    train_size = min(80000, len(data))
    for index in range(ENSEMBLE_SIZE):
        sample = rng.choice(len(data), size=train_size, replace=True)
        model = HistGradientBoostingClassifier(
            max_iter=55,
            learning_rate=0.08,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            random_state=SEED + index,
        )
        model.fit(matrix[sample], labels[sample])
        models.append(model)
        LOGGER.info("Fitted local health baseline %d/%d", index + 1, ENSEMBLE_SIZE)

    yield_model = HistGradientBoostingRegressor(
        max_iter=55,
        learning_rate=0.08,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        random_state=SEED,
    )
    yield_model.fit(matrix, yields)
    LOGGER.info("Loaded %s valid rows and fitted local baseline models", f"{len(data):,}")
    return data, models, yield_model


def _predict(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    matrix = make_model_matrix(frame).to_numpy(dtype=np.float32)
    probabilities = np.vstack([model.predict_proba(matrix)[:, 1] for model in HEALTH_MODELS])
    return probabilities.mean(axis=0), probabilities.std(axis=0)


def _predict_yield(frame: pd.DataFrame) -> np.ndarray:
    matrix = make_model_matrix(frame).to_numpy(dtype=np.float32)
    return YIELD_MODEL.predict(matrix)


PESTICIDE_NOTE = (
    "Review only; identify pest or weed species and follow local agricultural "
    "advice, crop-growth-stage guidance, label requirements, and safety rules."
)


def pesticide_recommendation(row: pd.Series) -> tuple[str, str]:
    """Create a conservative pesticide category suggestion for a field record."""
    if int(row["Crop_Health_Label"]) == 1:
        return "No pesticide suggested", "Observed health label is healthy."

    pest_damage = float(row["Pest_Damage"])
    weed_coverage = float(row["Weed_Coverage"])
    crop_stress = float(row["Crop_Stress_Indicator"])
    pest_hotspot = int(row["Pest_Hotspots"]) if pd.notna(row["Pest_Hotspots"]) else 0

    reasons = []
    if pest_hotspot == 1 or pest_damage >= 75:
        reasons.append("high pest indicator")
    if weed_coverage >= 3.9:
        reasons.append("high weed coverage")
    if crop_stress >= 75:
        reasons.append("high crop-stress reading")

    if pest_hotspot == 1 and weed_coverage >= 3.9:
        return "Integrated pest and weed review", "; ".join(reasons)
    if pest_damage >= 75 or pest_hotspot == 1:
        return "Pest-control category after field identification", "; ".join(reasons)
    if weed_coverage >= 3.9:
        return "Weed-control category after species identification", "; ".join(reasons)
    if pest_damage >= 50:
        return "Low-impact pest-monitoring and IPM review", "; ".join(reasons)
    if weed_coverage >= 1.6:
        return "Mechanical or targeted weed-review", "; ".join(reasons)
    if crop_stress >= 75:
        return "Check water and nutrient stress before pesticide use", "; ".join(reasons)
    return "Continue field observation; no pesticide suggested", "No severe pest or weed indicator."


def _filtered_data(query: dict[str, list[str]]) -> pd.DataFrame:
    data = DATA
    crop = query.get("crop", ["all"])[0]
    stage = query.get("stage", ["all"])[0]
    health = query.get("health", ["all"])[0]
    if crop in CROPS:
        data = data[data["Crop_Type"] == crop]
    if stage != "all":
        data = data[data["Crop_Growth_Stage"].astype(str) == stage]
    if health in ("0", "1"):
        data = data[data["Crop_Health_Label"] == int(health)]
    return data


def _overview(query: dict[str, list[str]]) -> dict[str, object]:
    data = _filtered_data(query)
    review_query = dict(query)
    review_query["health"] = ["all"]
    review_data = _filtered_data(review_query)
    if data.empty:
        return {
            "rows": 0, "healthy_rate": None, "mean_yield": None, "mean_temp": None,
            "review_count": int((review_data["Crop_Health_Label"] == 0).sum()),
            "crops": [], "groups": [], "metrics": {}, "stages": [],
            "source": DATA_PATH.name,
        }
    crop_rows = []
    for crop in CROPS:
        subset = data[data["Crop_Type"] == crop]
        if not subset.empty:
            crop_rows.append({
                "crop": crop,
                "rows": int(len(subset)),
                "healthy": round(float(subset["Crop_Health_Label"].mean()) * 100, 1),
                "unhealthy": round(float(1 - subset["Crop_Health_Label"].mean()) * 100, 1),
                "yield": _json_number(subset["Expected_Yield"].mean(), 1),
            })
    return {
        "rows": int(len(data)),
        "healthy_rate": round(float(data["Crop_Health_Label"].mean()) * 100, 1),
        "review_count": int((review_data["Crop_Health_Label"] == 0).sum()),
        "mean_yield": _json_number(data["Expected_Yield"].mean(), 1),
        "mean_temp": _json_number(data["Temperature"].mean(), 1),
        "crops": crop_rows,
        "stages": sorted(str(v) for v in DATA["Crop_Growth_Stage"].dropna().unique()),
        "source": DATA_PATH.name,
    }


def _scenario(query: dict[str, list[str]]) -> dict[str, object]:
    try:
        delta_temp = float(query.get("temp", ["1.5"])[0])
        rain_factor = float(query.get("rain", ["0.8"])[0])
    except ValueError as exc:
        raise ValueError("Temperature and rainfall scenario values must be numeric.") from exc
    if not -5 <= delta_temp <= 8 or not 0.2 <= rain_factor <= 1.5:
        raise ValueError("Scenario values are outside the allowed range.")

    requested_crop = query.get("crop", ["all"])[0]
    requested_stage = query.get("stage", ["all"])[0]
    selected_data = DATA
    if requested_crop in CROPS:
        selected_data = selected_data[selected_data["Crop_Type"] == requested_crop]
    if requested_stage != "all":
        selected_data = selected_data[selected_data["Crop_Growth_Stage"].astype(str) == requested_stage]
    rows = []
    for crop in CROPS:
        if requested_crop in CROPS and crop != requested_crop:
            continue
        subset = selected_data[selected_data["Crop_Type"] == crop]
        if len(subset) > PREDICTION_SAMPLE_SIZE:
            subset = subset.sample(PREDICTION_SAMPLE_SIZE, random_state=SEED)
        baseline_probability, baseline_spread = _predict(subset)
        baseline_yield = _predict_yield(subset)
        altered = subset.copy()
        altered["Temperature"] = altered["Temperature"] + delta_temp
        altered["Rainfall"] = altered["Rainfall"] * rain_factor
        altered = add_stress_indices(altered)
        scenario_probability, scenario_spread = _predict(altered)
        scenario_yield = _predict_yield(altered)
        rows.append({
            "crop": crop,
            "baseline": round(float(baseline_probability.mean()) * 100, 2),
            "scenario": round(float(scenario_probability.mean()) * 100, 2),
            "change": round(float((scenario_probability - baseline_probability).mean()) * 100, 2),
            "spread": round(float(scenario_spread.mean()) * 100, 2),
            "scenario_yield": _json_number(scenario_yield.mean(), 1),
            "yield_change": _json_number((scenario_yield - baseline_yield).mean(), 1),
            "vpd": _json_number(altered["VPD"].mean(), 3),
            "thermal_deviation": _json_number(altered["Thermal_Deviation"].mean(), 2),
            "aridity": _json_number(altered["Aridity_Index"].mean(), 3),
            "water_heat_stress": _json_number(altered["Water_Heat_Stress"].mean(), 2),
        })
    return {"delta_temp": delta_temp, "rain_factor": rain_factor, "crops": rows}


def _field_rows(query: dict[str, list[str]]) -> list[dict[str, object]]:
    data = _filtered_data(query)
    if data.empty:
        return []
    try:
        offset = max(0, int(query.get("offset", ["0"])[0]))
        limit = min(100, max(1, int(query.get("limit", ["10"])[0])))
    except ValueError as exc:
        raise ValueError("Page and page size must be whole numbers.") from exc
    data = data.copy()
    data["_review_score"] = (
        data["Crop_Stress_Indicator"].clip(0, 99) / 99 * 0.35
        + data["Pest_Damage"].clip(0, 99) / 99 * 0.30
        + (25 - data["Soil_Moisture"]).clip(0, 20) / 20 * 0.20
        + (0.6 - data["NDVI"]).clip(0, 0.8) / 0.8 * 0.15
    ) * 100
    data["_health_order"] = (data["Crop_Health_Label"] == 1).astype(int)
    data = data.sort_values(
        ["_health_order", "_review_score"],
        ascending=[True, False],
        kind="stable",
    )
    fields = [
        "Crop_Type", "Crop_Growth_Stage", "Temperature", "Humidity", "Rainfall",
        "Soil_Moisture", "NDVI", "Pest_Damage", "Crop_Stress_Indicator",
        "Weed_Coverage", "Pest_Hotspots", "Expected_Yield",
        "Crop_Health_Label", "_review_score",
    ]
    page = data.iloc[offset:offset + limit]
    rows = []
    for index, row in page[fields].iterrows():
        cues = []
        if row["Crop_Stress_Indicator"] >= 75:
            cues.append("High crop-stress reading")
        if row["Pest_Damage"] >= 74:
            cues.append("High pest-damage reading")
        if row["Soil_Moisture"] <= 12.56:
            cues.append("Low soil-moisture reading")
        if row["NDVI"] <= 0.40:
            cues.append("Low vegetation-index reading")
        if not cues:
            cues.append("Check field against observed health label")
        pesticide, pesticide_reason = pesticide_recommendation(row)
        values = {key: _json_number(row[key], 2) for key in fields if key not in {
            "Crop_Type", "Crop_Growth_Stage", "Crop_Health_Label", "_review_score",
        }}
        rows.append({
            "id": int(index) + 1,
            "crop": row["Crop_Type"],
            "stage": str(row["Crop_Growth_Stage"]),
            "health": int(row["Crop_Health_Label"]),
            "review_score": _json_number(row["_review_score"], 0),
            "review_cues": cues,
            "pesticide_recommendation": pesticide,
            "pesticide_reason": pesticide_reason,
            "pesticide_safety_note": PESTICIDE_NOTE,
            **values,
        })
    return rows


class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: object) -> None:
        LOGGER.info("%s - %s", self.address_string(), fmt % args)

    def _send(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload: object, status: int = 200) -> None:
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        self._send(status, "application/json; charset=utf-8", body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        try:
            if parsed.path == "/api/overview":
                self._json(_overview(query))
            elif parsed.path == "/api/scenario":
                self._json(_scenario(query))
            elif parsed.path == "/api/fields":
                self._json({"rows": _field_rows(query), "total": len(_filtered_data(query))})
            elif parsed.path == "/api/export":
                data = add_stress_indices(_filtered_data(query))
                recommendations = []
                for _, row in data.iterrows():
                    pesticide, reason = pesticide_recommendation(row)
                    recommendations.append({
                        "Pesticide_Recommendation": pesticide,
                        "Pesticide_Reason": reason,
                        "Pesticide_Safety_Note": PESTICIDE_NOTE,
                    })
                export = data.reset_index(drop=True).copy()
                recommendation_frame = pd.DataFrame(recommendations)
                export = pd.concat([export, recommendation_frame], axis=1)
                body = export.to_csv(index=False).encode("utf-8")
                filename = "fieldbook_records_with_recommendations.csv"
                self.send_response(200)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            elif parsed.path == "/api/health":
                null_count = int(DATA.isna().sum().sum())
                duplicate_count = int(DATA.duplicated().sum())
                self._json({
                    "ok": True,
                    "rows": int(len(DATA)),
                    "source": DATA_PATH.name,
                    "null_count": null_count,
                    "duplicate_count": duplicate_count,
                })
            else:
                self._serve_static(parsed.path)
        except (ValueError, IndexError) as exc:
            self._json({"error": str(exc)}, 400)
        except Exception:
            LOGGER.exception("Request failed: %s", parsed.path)
            self._json({"error": "The dashboard could not complete this request. Check the server log."}, 500)

    def _serve_static(self, request_path: str) -> None:
        if request_path == "/README.md":
            target = ROOT / "README.md"
            if target.is_file():
                self._send(200, "text/markdown; charset=utf-8", target.read_bytes())
                return
        relative = "index.html" if request_path in ("", "/") else request_path.lstrip("/")
        target = (STATIC_PATH / relative).resolve()
        if not target.is_relative_to(STATIC_PATH.resolve()) or not target.is_file():
            self._send(404, "text/plain; charset=utf-8", b"Not found")
            return
        content_type = "text/html; charset=utf-8" if target.suffix == ".html" else (
            "text/css; charset=utf-8" if target.suffix == ".css" else "text/javascript; charset=utf-8"
        )
        self._send(200, content_type, target.read_bytes())


if __name__ == "__main__":
    DATA, HEALTH_MODELS, YIELD_MODEL = _fit_models()
    # Model input columns are established by _fit_models before any requests run.
    LOGGER.info("Dashboard ready at http://%s:%d", HOST, PORT)
    ThreadingHTTPServer((HOST, PORT), DashboardHandler).serve_forever()
