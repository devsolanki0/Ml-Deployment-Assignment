from app import app

client = app.test_client()

valid = {
    'age_years': 4,
    'km_driven': 32000,
    'engine_cc': 150,
    'owner_count': 1,
    'brand_tier': 2
}

listings = [
    valid,
    {'age_years': 2, 'km_driven': 12000, 'engine_cc': 200, 'owner_count': 1, 'brand_tier': 3},
    {'age_years': 7, 'km_driven': 54000, 'engine_cc': 125, 'owner_count': 2, 'brand_tier': 1}
]


def test_valid_input():
    res = client.post('/predict', json=valid)
    print('valid:', res.status_code, res.get_json())
    assert res.status_code == 200


def test_missing_field():
    bad = dict(valid)
    del bad['engine_cc']
    res = client.post('/predict', json=bad)
    print('missing field:', res.status_code, res.get_json())
    assert res.status_code == 400


def test_non_numeric():
    bad = dict(valid)
    bad['km_driven'] = 'lots'
    res = client.post('/predict', json=bad)
    print('non numeric:', res.status_code, res.get_json())
    assert res.status_code == 400


def test_age_out_of_range():
    bad = dict(valid)
    bad['age_years'] = 35
    res = client.post('/predict', json=bad)
    print('age out of range:', res.status_code, res.get_json())
    assert res.status_code == 400


def test_negative_km():
    bad = dict(valid)
    bad['km_driven'] = -500
    res = client.post('/predict', json=bad)
    print('negative km:', res.status_code, res.get_json())
    assert res.status_code == 400


def test_not_json():
    res = client.post('/predict', data='hello', content_type='text/plain')
    print('not json:', res.status_code, res.get_json())
    assert res.status_code == 400


def test_batch_matches_single():
    singles = []
    for item in listings:
        r = client.post('/predict', json=item)
        assert r.status_code == 200
        singles.append(r.get_json()['predicted_price_inr'])

    batch_res = client.post('/predict_batch', json=listings)
    print('batch:', batch_res.status_code, batch_res.get_json())
    print('singles:', singles)
    assert batch_res.status_code == 200
    assert batch_res.get_json()['predictions'] == singles


def test_batch_empty():
    res = client.post('/predict_batch', json=[])
    print('batch empty:', res.status_code, res.get_json())
    assert res.status_code == 400


def test_batch_too_large():
    res = client.post('/predict_batch', json=[valid] * 101)
    print('batch too large:', res.status_code, res.get_json())
    assert res.status_code == 400


if __name__ == '__main__':
    test_valid_input()
    test_missing_field()
    test_non_numeric()
    test_age_out_of_range()
    test_negative_km()
    test_not_json()
    test_batch_matches_single()
    test_batch_empty()
    test_batch_too_large()
    print('all tests passed')
