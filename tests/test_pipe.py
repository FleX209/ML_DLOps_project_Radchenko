import pickle

import numpy as np
import pandas as pd

import train


def tiny():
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


def test_pred_count():
    df = tiny()
    X = train.prep(df)
    y = df['price']
    mdl = train.make_mdl()
    mdl.fit(X, np.log1p(y))
    pred = mdl.predict(X.iloc[:3])
    assert pred.shape==(3,)
    assert np.isfinite(pred).all()


def test_pickle(tmp_path):
    df = tiny()
    X = train.prep(df)
    y = df['price']
    mdl = train.make_mdl()
    mdl.fit(X, np.log1p(y))
    path = tmp_path / 'model.pkl'
    with open(path,'wb') as f:
        pickle.dump(mdl, f)
    with open(path,'rb') as f:
        loaded = pickle.load(f)
    a = mdl.predict(X)
    b = loaded.predict(X)
    assert np.allclose(a, b)
