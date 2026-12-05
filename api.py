import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel


class Listing(BaseModel):
    latitude: float
    longitude: float
    accommodates: float
    bathrooms: float | None = None
    bedrooms: float | None = None
    beds: float | None = None
    minimum_nights: float | None = None
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


@asynccontextmanager
async def lifespan(app):
    path = Path(os.environ.get('MODEL_DIR', 'artifacts')) / 'model.pkl'
    with open(path,'rb') as f:
        app.state.mdl = pickle.load(f)
    print('модель', path)
    yield


app = FastAPI(lifespan=lifespan)


@app.post('/predict')
def predict(row: Listing):
    X = pd.DataFrame([row.model_dump()])
    price = float(np.expm1(app.state.mdl.predict(X)[0]))
    return {'price': round(price, 2)}
