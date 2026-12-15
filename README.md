# SmartWatt AI
**Household Electricity Consumption Prediction Using Artificial Neural Networks (ANN)**

A lightweight Flask web application that predicts estimated daily and monthly household electricity consumption using an MLPRegressor artificial neural network.

## Features
- Household/appliance input form
- ANN-based daily kWh prediction
- Estimated monthly consumption and illustrative bill
- Prediction history stored in SQLite
- Dashboard and project explanation pages

## Requirements
- Python 3.10 or newer
- VS Code (recommended)

## Run on Windows PowerShell

Open PowerShell in this project folder and run:

```powershell
py -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train_model.py
python app.py
```

Open the local address printed by Flask (normally `http://127.0.0.1:5000`).

If PowerShell blocks activation, run:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

## Important dataset note
The training script creates a **synthetic demonstration dataset** if `dataset/electricity_data.csv` does not exist. It is generated from approximate appliance energy assumptions and is useful for testing the end-to-end application. It is **not measured household data**, so do not present its predictions or model scores as validated real-world results. For a research-quality project, replace it with a documented real dataset and retrain the model.

## Tariff note
The example bill uses a configurable flat estimate of ₹6 per kWh in `app.py`. Actual domestic electricity bills may use slabs, fixed charges, taxes, and provider-specific rules. Update the calculation to match the tariff you are studying.

## ANN details
- Model: Multi-Layer Perceptron Regressor
- Hidden layers: 64 and 32 neurons
- Activation: ReLU
- Optimizer: Adam
- Training: supervised regression with backpropagation
- Output: estimated daily household electricity consumption (kWh)

## Project structure
```text
SmartWatt_AI/
├── app.py
├── train_model.py
├── requirements.txt
├── dataset/
├── model/
├── database/
├── templates/
└── static/
```
