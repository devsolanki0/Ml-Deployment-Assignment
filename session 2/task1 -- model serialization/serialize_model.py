import os
import time
import pickle
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

df = pd.read_csv("bike_listings.csv")
X = df.drop(columns=["price_inr"])
y = df["price_inr"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42)
model.fit(X_train, y_train)

with open("bike_model.pkl", "wb") as f:
    pickle.dump(model, f)

joblib.dump(model, "bike_model.joblib")

start = time.perf_counter()
with open("bike_model.pkl", "rb") as f:
    pkl_model = pickle.load(f)
pkl_load_ms = (time.perf_counter() - start) * 1000

start = time.perf_counter()
joblib_model = joblib.load("bike_model.joblib")
joblib_load_ms = (time.perf_counter() - start) * 1000

pkl_preds = pkl_model.predict(X_test)
joblib_preds = joblib_model.predict(X_test)
same = np.array_equal(pkl_preds, joblib_preds)
print("Predictions equal:", same)

pkl_size_kb = os.path.getsize("bike_model.pkl") / 1024
joblib_size_kb = os.path.getsize("bike_model.joblib") / 1024

compare_df = pd.DataFrame([
    {
        "format": "pickle",
        "file_size_kb": round(pkl_size_kb, 2),
        "load_time_ms": round(pkl_load_ms, 2)
    },
    {
        "format": "joblib",
        "file_size_kb": round(joblib_size_kb, 2),
        "load_time_ms": round(joblib_load_ms, 2)
    }
])

compare_df.to_csv("serialization_compare.csv", index=False)
print(compare_df)
