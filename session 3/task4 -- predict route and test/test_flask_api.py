from app import app

client = app.test_client()

payload = {
    'age_years': 4,
    'km_driven': 32000,
    'engine_cc': 150,
    'owner_count': 1,
    'brand_tier': 2
}

res = client.post('/predict', json=payload)
print(res.status_code, res.get_json())
