import os
import json
from datetime import date
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

df = pd.read_csv("bike_listings.csv")
X = df.drop(columns=["price_inr"])
y = df["price_inr"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

os.makedirs("models", exist_ok=True)
today = date.today().isoformat()

v1_params = {"n_estimators": 100, "max_depth": 8, "random_state": 42}
v1 = RandomForestRegressor(**v1_params)
v1.fit(X_train, y_train)
v1_mae = mean_absolute_error(y_test, v1.predict(X_test))
joblib.dump(v1, os.path.join("models", "bike_price_v1.joblib"))

v2_params = {"n_estimators": 200, "max_depth": 12, "random_state": 42}
v2 = RandomForestRegressor(**v2_params)
v2.fit(X_train, y_train)
v2_mae = mean_absolute_error(y_test, v2.predict(X_test))
joblib.dump(v2, os.path.join("models", "bike_price_v2.joblib"))

registry = {
    "v1": {
        "file_name": "bike_price_v1.joblib",
        "parameters": v1_params,
        "test_mae": round(float(v1_mae), 4),
        "training_rows": len(X_train),
        "date_saved": today
    },
    "v2": {
        "file_name": "bike_price_v2.joblib",
        "parameters": v2_params,
        "test_mae": round(float(v2_mae), 4),
        "training_rows": len(X_train),
        "date_saved": today
    }
}

with open(os.path.join("models", "model_registry.json"), "w", encoding="utf-8") as f:
    json.dump(registry, f, indent=2)

print("v1 MAE:", round(float(v1_mae), 4))
print("v2 MAE:", round(float(v2_mae), 4))
print("Registry saved to models/model_registry.json")
