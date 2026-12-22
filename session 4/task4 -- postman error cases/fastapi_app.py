import os
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI()

model_path = os.path.join(os.path.dirname(__file__), 'models', 'bike_price_v1.joblib')
model = joblib.load(model_path)
MODEL_VERSION = 'v1'
COLUMNS = ['age_years', 'km_driven', 'engine_cc', 'owner_count', 'brand_tier']


class BikeListing(BaseModel):
    age_years: float = Field(ge=0, le=30)
    km_driven: float = Field(ge=0)
    engine_cc: float = Field(ge=70, le=500)
    owner_count: int = Field(ge=1, le=5)
    brand_tier: int = Field(ge=1, le=3)


@app.get('/health')
def health():
    return {'status': 'ok', 'model_version': MODEL_VERSION}


@app.post('/predict')
def predict(listing: BikeListing):
    row = pd.DataFrame([[
        listing.age_years,
        listing.km_driven,
        listing.engine_cc,
        listing.owner_count,
        listing.brand_tier
    ]], columns=COLUMNS)
    pred = round(float(model.predict(row)[0]))
    return {
        'predicted_price_inr': pred,
        'model_version': MODEL_VERSION
    }
