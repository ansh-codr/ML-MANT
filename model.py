import json
from pathlib import Path
from typing import Dict, Tuple

import joblib

BASE_DIR = Path(__file__).parent
MODEL_FILE = BASE_DIR / "model.joblib"
META_FILE = BASE_DIR / "model_meta.json"

_model = joblib.load(MODEL_FILE)
_meta = json.loads(META_FILE.read_text())


def predict_cost(feature_values: Dict[str, float]) -> Dict[str, object]:
    feature_names = _meta["feature_names"]
    row = [[float(feature_values.get(name, 0.0)) for name in feature_names]]
    prediction = float(_model.predict(row)[0])
    residuals = _meta["residual_quantiles"]

    intervals = {
        "p80": {
            "lower": prediction + residuals["p10"],
            "upper": prediction + residuals["p90"],
        },
        "p95": {
            "lower": prediction + residuals["p025"],
            "upper": prediction + residuals["p975"],
        },
    }

    drivers = sorted(
        _meta["feature_importances"].items(), key=lambda item: item[1], reverse=True
    )

    return {
        "prediction": prediction,
        "intervals": intervals,
        "top_drivers": drivers,
    }
