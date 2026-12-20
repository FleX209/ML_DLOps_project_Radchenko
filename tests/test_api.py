import pickle

import numpy as np
from fastapi.testclient import TestClient

import train


def tiny():
    import pandas as pd
    df = pd.DataFrame({
        'latitude': [51.5, 51.51, 51.52, 51.49, 51.48, 51.53, 51.47, 51.54],
        'longitude': [-0.1, -0.11, -0.12, -0.09, -0.08, -0.13, -0.07, -0.14],
        'accommodates': [2, 3, 4, 2, 5, 3, 2, 6],
        'bathrooms': [1.0, 1.0, None, 1.0, 2.0, 1.5, 1.0, 2.0],
        'bedrooms': [1.0, 1.0, 2.0, 1.0, None, 1.0, 1.0, 3.0],
        'beds': [1.0, 2.0, 2.0, 1.0, 3.0, 2.0, 1.0, 3.0],
        'minimum_nights': [2.0, 3.0, 1.0, 2.0, 4.0, 2.0, 1.0, 5.0],
        'neighbourhood_cleansed': ['A','B','A','C','B','A','C','B'],
        'property_type': ['flat','room','flat','flat','house','flat','room','house'],
        'room_type': ['Entire home/apt','Private room','Entire home/apt','Entire home/apt','Entire home/apt','Entire home/apt','Private room','Entire home/apt'],
        'price': [100.0, 80.0, 140.0, 90.0, 200.0, 130.0, 70.0, 250.0],
    })
    return df


def test_predict(tmp_path, monkeypatch):
    df = tiny()
    X = train.prep(df)
    y = df['price']
    mdl = train.make_mdl()
    mdl.fit(X, np.log1p(y))
    path = tmp_path / 'model.pkl'
    with open(path,'wb') as f:
        pickle.dump(mdl, f)

    monkeypatch.setenv('MODEL_DIR', str(tmp_path))
    import api
    row = X.iloc[0].to_dict()
    with TestClient(api.app) as client:
        r = client.post('/predict', json=row)
    assert r.status_code==200
    body = r.json()
    assert 'price' in body
    assert body['price']>0
    one = float(np.expm1(mdl.predict(X.iloc[[0]])[0]))
    assert abs(body['price'] - round(one, 2)) < 0.02
