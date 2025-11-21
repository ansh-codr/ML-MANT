import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).parent
DATA_FILE = BASE_DIR / "chicago_permits_sample.csv"
MODEL_FILE = BASE_DIR / "model.joblib"
META_FILE = BASE_DIR / "model_meta.json"


def main() -> None:
    df = pd.read_csv(DATA_FILE)
    feature_cols = [col for col in df.columns if col != "cost"]
    X = df[feature_cols]
    y = df["cost"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    train_preds = model.predict(X_train)
    residuals = y_train - train_preds
    quantiles = {
        "p10": float(np.quantile(residuals, 0.10)),
        "p90": float(np.quantile(residuals, 0.90)),
        "p025": float(np.quantile(residuals, 0.025)),
        "p975": float(np.quantile(residuals, 0.975)),
    }

    test_preds = model.predict(X_test)
    mae = float(mean_absolute_error(y_test, test_preds))

    feature_importances = dict(zip(feature_cols, model.feature_importances_.tolist()))

    meta = {
        "feature_names": feature_cols,
        "residual_quantiles": quantiles,
        "test_mae": mae,
        "train_rows": int(len(X_train)),
        "feature_importances": feature_importances,
    }

    joblib.dump(model, MODEL_FILE)
    META_FILE.write_text(json.dumps(meta, indent=2))

    print("model saved to", MODEL_FILE)
    print("metadata saved to", META_FILE)


if __name__ == "__main__":
    main()
