import os
import joblib
from flask import Flask, jsonify

app = Flask(__name__)

model_path = os.path.join(os.path.dirname(__file__), 'models', 'bike_price_v1.joblib')
model = joblib.load(model_path)
MODEL_VERSION = 'v1'


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'model_version': MODEL_VERSION})


if __name__ == '__main__':
    app.run(port=5000)
