import os
import joblib
import pandas as pd
from flask import Flask, jsonify, request

app = Flask(__name__)

model_path = os.path.join(os.path.dirname(__file__), 'models', 'bike_price_v1.joblib')
model = joblib.load(model_path)
MODEL_VERSION = 'v1'
COLUMNS = ['age_years', 'km_driven', 'engine_cc', 'owner_count', 'brand_tier']


def check_listing(data):
    if not isinstance(data, dict):
        return 'request body must be a json object'
    for col in COLUMNS:
        if col not in data:
            return f'missing field: {col}'
        val = data[col]
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return f'{col} must be a number'
    if data['age_years'] < 0 or data['age_years'] > 30:
        return 'age_years must be between 0 and 30'
    if data['km_driven'] < 0:
        return 'km_driven cannot be negative'
    return None


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'model_version': MODEL_VERSION})


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(silent=True)
    if data is None:
        return jsonify({'error': 'invalid json body'}), 400
    err = check_listing(data)
    if err:
        return jsonify({'error': err}), 400
    row = pd.DataFrame([[data[c] for c in COLUMNS]], columns=COLUMNS)
    pred = round(float(model.predict(row)[0]))
    return jsonify({
        'predicted_price_inr': pred,
        'model_version': MODEL_VERSION
    })


@app.route('/predict_batch', methods=['POST'])
def predict_batch():
    data = request.get_json(silent=True)
    if not isinstance(data, list):
        return jsonify({'error': 'body must be a json list'}), 400
    if len(data) == 0:
        return jsonify({'error': 'list cannot be empty'}), 400
    if len(data) > 100:
        return jsonify({'error': 'maximum 100 items allowed'}), 400

    rows = []
    for i, item in enumerate(data):
        err = check_listing(item)
        if err:
            return jsonify({'error': f'item {i}: {err}'}), 400
        rows.append([item[c] for c in COLUMNS])

    df = pd.DataFrame(rows, columns=COLUMNS)
    preds = [round(float(p)) for p in model.predict(df)]
    return jsonify({
        'predictions': preds,
        'model_version': MODEL_VERSION
    })


if __name__ == '__main__':
    app.run(port=5000)
