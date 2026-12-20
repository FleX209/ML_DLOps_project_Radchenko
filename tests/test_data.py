import io

import pandas as pd

import train


def test_prep():
    df = pd.DataFrame({
        'listing_id': [1, 2, 3],
        'snapshot_date': ['2025-01-01','2025-01-01','2025-01-01'],
        'latitude': [51.5, 51.6, 51.4],
        'longitude': [-0.1, -0.2, -0.3],
        'accommodates': [2, 4, 3],
        'bathrooms': [1.0, None, 1.5],
        'bedrooms': [1.0, 2.0, None],
        'beds': [1.0, 2.0, 2.0],
        'minimum_nights': [2.0, 3.0, 1.0],
        'neighbourhood_cleansed': ['Westminster','Camden','Hackney'],
        'property_type': ['Entire rental unit','Private room in home','Entire condo'],
        'room_type': ['Entire home/apt','Private room','Entire home/apt'],
        'price': [120.0, 80.0, 150.0],
    })
    out = train.prep(df)
    assert list(out.columns) == train.num_cols + train.cat_cols
    assert out.shape==(3, 10)
    assert 'listing_id' not in out.columns
    assert 'price' not in out.columns

    assert out['bathrooms'].isna().sum() == 1


def test_read(monkeypatch):
    csv = (
        'listing_id,latitude,longitude,accommodates,bathrooms,bedrooms,beds,'
        'minimum_nights,neighbourhood_cleansed,property_type,room_type,price\n'
        '1,51.5,-0.1,2,1,1,1,2,Westminster,Entire rental unit,Entire home/apt,120\n'
        '2,51.6,-0.2,4,1,2,2,3,Camden,Private room in home,Private room,80\n'
    )

    class Fake:
        def get_object(self, Bucket, Key):
            return {'Body': io.BytesIO(csv.encode())}

    monkeypatch.setenv('S3_ENDPOINT_URL', 'http://example')
    monkeypatch.setenv('AWS_ACCESS_KEY_ID', 'id')
    monkeypatch.setenv('AWS_SECRET_ACCESS_KEY', 'secret')
    monkeypatch.setenv('S3_BUCKET', 'bucket')
    monkeypatch.setenv('S3_KEY', 'key')
    monkeypatch.setattr(train.boto3, 'client', lambda *a, **k: Fake())

    df = train.read_s3_csv()
    assert df.shape == (2, 12)
    assert df['price'].tolist() == [120, 80]
