"""
Train a small ANN regression model for the SmartWatt AI demonstration.
The included dataset is synthetic and is intended for project development/testing.
Replace it with measured household electricity data for meaningful real-world use.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset" / "electricity_data.csv"
MODEL_DIR = ROOT / "model"
FEATURES = [
    "family_members", "fans", "lights", "ac_units", "refrigerators",
    "tv_units", "washing_machines", "fan_hours", "light_hours",
    "ac_hours", "tv_hours", "washing_hours"
]

def create_demo_dataset(path, rows=2500, seed=42):
    rng = np.random.default_rng(seed)
    family = rng.integers(1, 8, rows)
    fans = rng.integers(1, 7, rows)
    lights = rng.integers(2, 13, rows)
    ac = rng.integers(0, 4, rows)
    fridge = rng.integers(1, 3, rows)
    tv = rng.integers(0, 4, rows)
    washer = rng.integers(0, 2, rows)
    fan_h = rng.uniform(2, 18, rows)
    light_h = rng.uniform(2, 12, rows)
    ac_h = rng.uniform(0, 12, rows)
    tv_h = rng.uniform(0, 10, rows)
    washer_h = rng.uniform(0, 1.5, rows)

    # Approximate appliance energy model + small random variation.
    daily = (
        fans * fan_h * 0.075 +
        lights * light_h * 0.012 +
        ac * ac_h * 1.2 +
        fridge * 1.2 +
        tv * tv_h * 0.09 +
        washer * washer_h * 0.5 +
        family * 0.18 +
        rng.normal(0, 0.35, rows)
    )
    data = pd.DataFrame({
        "family_members": family, "fans": fans, "lights": lights,
        "ac_units": ac, "refrigerators": fridge, "tv_units": tv,
        "washing_machines": washer, "fan_hours": fan_h,
        "light_hours": light_h, "ac_hours": ac_h, "tv_hours": tv_h,
        "washing_hours": washer_h, "daily_kwh": np.maximum(daily, 0.2)
    })
    path.parent.mkdir(exist_ok=True)
    data.to_csv(path, index=False)

def main():
    if not DATA.exists():
        create_demo_dataset(DATA)
        print(f"Created synthetic demo dataset: {DATA}")
    df = pd.read_csv(DATA)
    X, y = df[FEATURES], df["daily_kwh"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    model = MLPRegressor(
        hidden_layer_sizes=(64, 32), activation="relu",
        solver="adam", learning_rate_init=0.001,
        max_iter=700, early_stopping=True, random_state=42
    )
    model.fit(X_train_scaled, y_train)
    predictions = model.predict(X_test_scaled)
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "ann_model.pkl")
    joblib.dump(scaler, MODEL_DIR / "scaler.pkl")
    print("ANN model trained and saved.")
    print(f"MAE:  {mean_absolute_error(y_test, predictions):.3f} kWh/day")
    print(f"RMSE: {mean_squared_error(y_test, predictions) ** 0.5:.3f} kWh/day")
    print(f"R2:   {r2_score(y_test, predictions):.3f}")

if __name__ == "__main__":
    main()
