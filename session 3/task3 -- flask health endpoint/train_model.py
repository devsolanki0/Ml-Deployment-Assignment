import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

rng = np.random.default_rng(42)
n = 1000

age_years = rng.integers(0, 16, size=n)
km_driven = np.clip((age_years * rng.integers(4500, 10000, size=n)) + rng.integers(500, 6000, size=n), 0, 200000)
engine_cc = rng.choice([100, 110, 125, 150, 160, 180, 200, 250, 350, 500], size=n)
owner_count = rng.choice([1, 2, 3, 4], size=n, p=[0.6, 0.25, 0.1, 0.05])
brand_tier = rng.choice([1, 2, 3], size=n, p=[0.4, 0.4, 0.2])

base_price = 35000 + engine_cc * 380 + brand_tier * 14000
depreciation = age_years * 4200 + km_driven * 0.28 + (owner_count - 1) * 5500
noise = rng.normal(0, 4500, size=n)
price_inr = np.clip(np.round(base_price - depreciation + noise), 15000, None)

df = pd.DataFrame({
    'age_years': age_years,
    'km_driven': km_driven,
    'engine_cc': engine_cc,
    'owner_count': owner_count,
    'brand_tier': brand_tier,
    'price_inr': price_inr
})

features = ['age_years', 'km_driven', 'engine_cc', 'owner_count', 'brand_tier']
X = df[features]
y = df['price_inr']

model = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42)
model.fit(X, y)

os.makedirs('models', exist_ok=True)
joblib.dump(model, 'models/bike_price_v1.joblib')
print('saved models/bike_price_v1.joblib')
