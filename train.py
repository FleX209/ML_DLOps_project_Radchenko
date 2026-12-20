import os
import pickle
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
num_cols = ['latitude','longitude','accommodates','bathrooms','bedrooms','beds','minimum_nights']
cat_cols = ['neighbourhood_cleansed','property_type','room_type']


def read_s3_csv():
    s3 = boto3.client(
        's3',
        endpoint_url=os.environ['S3_ENDPOINT_URL'],
        aws_access_key_id=os.environ['AWS_ACCESS_KEY_ID'],
        aws_secret_access_key=os.environ['AWS_SECRET_ACCESS_KEY'],
        region_name='ru-central1',
    )
    resp = s3.get_object(Bucket=os.environ['S3_BUCKET'], Key=os.environ['S3_KEY'])
    return pd.read_csv(resp['Body'])


def prep(df):
    cols = ['latitude','longitude','accommodates','bathrooms','bedrooms','beds','minimum_nights','neighbourhood_cleansed','property_type','room_type']
    return df[cols].copy()


def make_mdl(alpha=1.0):
    num_pipe = Pipeline([
        ('fill',SimpleImputer(strategy='median')),
        ('scale',StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ('fill',SimpleImputer(strategy='constant', fill_value='missing')),
        ('encode',OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ])

    prep_cols = ColumnTransformer([
        ('numbers', num_pipe, ['latitude','longitude','accommodates','bathrooms','bedrooms','beds','minimum_nights']),
        ('category', cat_pipe, ['neighbourhood_cleansed','property_type','room_type']),
    ], remainder='drop')
    mdl = Pipeline([
        ('prepare', prep_cols),
        ('model', Ridge(alpha=alpha)),
    ])
    return mdl


def main():
    load_dotenv()
    df = read_s3_csv()
    print(df.shape)

    X = prep(df)
    y = df['price'].copy()

    Xtr, Xrest, ytr, yrest = train_test_split(X, y, test_size=0.4, random_state=SEED)
    Xva, Xte, yva, yte = train_test_split(Xrest, yrest, test_size=0.5, random_state=SEED)
    print(len(Xtr), len(Xva), len(Xte))

    mdl = make_mdl()
    mdl.fit(Xtr, np.log1p(ytr))

    pred = np.expm1(mdl.predict(Xte))
    print('mae', round(mean_absolute_error(yte, pred), 3))
    print('r2', round(r2_score(yte, pred), 3))

    out = Path(os.environ.get('MODEL_DIR', 'artifacts'))
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'model.pkl'
    with open(path,'wb') as f:
        pickle.dump(mdl, f)
    print('сохранил', path, path.stat().st_size)


if __name__ == '__main__':
    main()
