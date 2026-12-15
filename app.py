
from flask import Flask, render_template, request, redirect, url_for, flash
import joblib
import pandas as pd
import sqlite3
from pathlib import Path
from datetime import datetime
import json

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "ann_model.pkl"
SCALER_PATH = BASE_DIR / "model" / "scaler.pkl"
DB_PATH = BASE_DIR / "database" / "smartwatt.db"

app = Flask(__name__)
app.secret_key = "change-this-secret-key"

FEATURES = [
    "family_members", "fans", "lights", "ac_units", "refrigerators",
    "tv_units", "washing_machines", "fan_hours", "light_hours",
    "ac_hours", "tv_hours", "washing_hours"
]


# Fuzzy Logic Membership Functions

def trapmf(x, a, b, c, d):
    if x < a or x > d:
        return 0.0
    if b <= x <= c:
        return 1.0
    if a <= x < b:
        return (x - a) / (b - a) if b != a else 1.0
    if c < x <= d:
        return (d - x) / (d - c) if d != c else 1.0
    return 0.0


def trimf(x, a, b, c):
    if x <= a or x >= c:
        return 0.0
    if x == b:
        return 1.0
    if x < b:
        return (x - a) / (b - a)
    return (c - x) / (c - b)


def fuzzy_classification(monthly_kwh):

    levels = {
        "Low": trapmf(monthly_kwh, 0, 0, 80, 150),
        "Moderate": trimf(monthly_kwh, 100, 220, 340),
        "High": trimf(monthly_kwh, 250, 400, 550),
        "Very High": trapmf(monthly_kwh, 400, 550, 1000, 1000)
    }

    classification = max(levels, key=levels.get)

    return classification, levels


# Appliance-wise Consumption Analysis

def appliance_analysis(values):

    consumption = {
        "Fans": values["fans"] * values["fan_hours"] * 0.075,
        "Lights": values["lights"] * values["light_hours"] * 0.012,
        "Air Conditioner": values["ac_units"] * values["ac_hours"] * 1.2,
        "Refrigerator": values["refrigerators"] * 1.2,
        "Television": values["tv_units"] * values["tv_hours"] * 0.09,
        "Washing Machine": values["washing_machines"] * values["washing_hours"] * 0.5
    }

    return consumption


# 30-Day Electricity Forecast

def generate_forecast(daily_kwh):

    forecast = []

    for day in range(1, 31):
        forecast.append({
            "day": day,
            "consumption": round(daily_kwh, 2)
        })

    return forecast


# Intelligent Energy Recommendations

def generate_recommendations(appliances):

    recommendations = []

    highest = max(appliances, key=appliances.get)

    recommendations.append(
        f"{highest} has the highest estimated daily consumption."
    )

    if appliances["Air Conditioner"] > 3:
        recommendations.append(
            "Reduce unnecessary air conditioner operating hours."
        )

    if appliances["Fans"] > 2:
        recommendations.append(
            "Consider using energy-efficient ceiling fans."
        )

    if appliances["Lights"] > 0.5:
        recommendations.append(
            "Replace conventional lights with LED bulbs."
        )

    if appliances["Television"] > 1:
        recommendations.append(
            "Switch off televisions when not in use."
        )

    recommendations.append(
        "Monitor your electricity consumption regularly."
    )

    return recommendations


# Database Initialization

def init_db():

    DB_PATH.parent.mkdir(exist_ok=True)

    with sqlite3.connect(DB_PATH) as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                daily_kwh REAL NOT NULL,
                monthly_kwh REAL NOT NULL,
                estimated_bill REAL NOT NULL,
                inputs TEXT NOT NULL
            )
        """)


# Load ANN Model

def load_model():

    if not MODEL_PATH.exists() or not SCALER_PATH.exists():
        return None, None

    return joblib.load(MODEL_PATH), joblib.load(SCALER_PATH)


# Home Page

@app.route("/")
def home():

    return render_template("index.html")


# Dashboard

@app.route("/dashboard")
def dashboard():

    init_db()

    with sqlite3.connect(DB_PATH) as con:
        rows = con.execute(
            "SELECT created_at, daily_kwh, monthly_kwh, estimated_bill "
            "FROM predictions ORDER BY id DESC LIMIT 10"
        ).fetchall()

    total = len(rows)
    latest = rows[0] if rows else None

    return render_template(
        "dashboard.html",
        rows=rows,
        total=total,
        latest=latest
    )


# Electricity Prediction

@app.route("/predict", methods=["GET", "POST"])
def predict():

    if request.method == "GET":
        return render_template("prediction.html")

    try:

        values = {
            key: float(request.form.get(key, 0))
            for key in FEATURES
        }

        if any(v < 0 for v in values.values()):
            raise ValueError("Please enter zero or positive values.")

        model, scaler = load_model()

        if model is None:
            flash("ANN model not found. Run train_model.py first.", "error")
            return redirect(url_for("predict"))

        x = pd.DataFrame(
            [[values[k] for k in FEATURES]],
            columns=FEATURES
        )

        pred = float(model.predict(scaler.transform(x))[0])

        daily_kwh = max(0.0, pred)
        monthly_kwh = daily_kwh * 30

        # Example tariff estimate
        estimated_bill = monthly_kwh * 6.0

        # Save prediction in database
        with sqlite3.connect(DB_PATH) as con:
            con.execute(
                """INSERT INTO predictions
                (created_at, daily_kwh, monthly_kwh, estimated_bill, inputs)
                VALUES (?, ?, ?, ?, ?)""",
                (
                    datetime.now().strftime("%Y-%m-%d %H:%M"),
                    daily_kwh,
                    monthly_kwh,
                    estimated_bill,
                    json.dumps(values)
                )
            )

        # Fuzzy Logic Classification
        classification, fuzzy_levels = fuzzy_classification(monthly_kwh)

        # Appliance Analysis
        appliances = appliance_analysis(values)

        # Generate 30-day baseline projection
        forecast = generate_forecast(daily_kwh)

        # Generate intelligent recommendations
        recommendations = generate_recommendations(appliances)

        # Consumption Alert
        if classification in ["High", "Very High"]:
            alert = "Warning: Your household electricity consumption is high!"
        else:
            alert = "Your household electricity consumption is within the lower range."

        return render_template(
            "result.html",
            daily=round(daily_kwh, 2),
            monthly=round(monthly_kwh, 2),
            bill=round(estimated_bill, 2),
            classification=classification,
            fuzzy_levels=fuzzy_levels,
            appliances=appliances,
            forecast=forecast,
            recommendations=recommendations,
            alert=alert
        )

    except ValueError as exc:

        flash(str(exc), "error")
        return redirect(url_for("predict"))

    except Exception as exc:

        app.logger.exception("ANN Prediction Error")
        flash(f"Prediction Error: {exc}", "error")
        return redirect(url_for("predict"))


# Prediction History

@app.route("/history")
def history():

    init_db()

    with sqlite3.connect(DB_PATH) as con:
        rows = con.execute(
            "SELECT created_at, daily_kwh, monthly_kwh, estimated_bill "
            "FROM predictions ORDER BY id DESC"
        ).fetchall()

    return render_template("history.html", rows=rows)


# About Page

@app.route("/about")
def about():

    return render_template("about.html")


# Run Application

if __name__ == "__main__":

    init_db()
    app.run(debug=True)
