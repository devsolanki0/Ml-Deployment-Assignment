import os
import joblib
import pandas as pd
from flask import Flask, jsonify, request

app = Flask(__name__)

model_path = os.path.join(os.path.dirname(__file__), 'models', 'bike_price_v1.joblib')
model = joblib.load(model_path)
MODEL_VERSION = 'v1'
COLUMNS = ['age_years', 'km_driven', 'engine_cc', 'owner_count', 'brand_tier']


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'model_version': MODEL_VERSION})


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    row = pd.DataFrame([[data[c] for c in COLUMNS]], columns=COLUMNS)
    pred = round(float(model.predict(row)[0]))
    return jsonify({
        'predicted_price_inr': pred,
        'model_version': MODEL_VERSION
    })


if __name__ == '__main__':
    app.run(port=5000)
