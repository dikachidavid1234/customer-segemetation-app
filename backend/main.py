from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field


# locate and load our model
MODEL_PATH = Path(__file__).parent / "models" / "segmentation_model.joblib"
bundle = joblib.load(MODEL_PATH)
scaler = bundle["scaler"]
model = bundle["model"]
segment_names = bundle["segment_names"]
features = bundle["features"]

# what each segment means and what the business should do (from the notebook)
SEGMENT_INFO = {
    "Champions": {
        "description": "Bought very recently, order often and spend the most.",
        "action": "Protect them: loyalty rewards, early access to new products, personal service."
    },
    "Steady Regulars": {
        "description": "Order several times a year with solid spend, but their last order was a couple of months ago.",
        "action": "Keep them engaged: reminder emails, bundle offers and cross-selling."
    },
    "Recent Occasional Buyers": {
        "description": "Bought recently, but only a couple of times and with low spend.",
        "action": "Build the habit: welcome series, second-purchase discount, product recommendations."
    },
    "Lapsed Customers": {
        "description": "Have not bought for about half a year, usually only once.",
        "action": "Run a low-cost win-back campaign (for example one discount email)."
    }
}

# create the fast api
app = FastAPI(
    title="Customer Segmentation API",
    description="An API that assigns a customer to a purchasing-behaviour segment",
    version="1.0"
)


# define the expected customer information
class Customer(BaseModel):
    Recency: int = Field(ge=0)
    Frequency: int = Field(ge=1)
    Monetary: float = Field(gt=0)


# Api for home page / Health check
@app.get("/")
def home():
    return {
        "message": "Customer segmentation API is running."
    }


# prediction endpoint
@app.post("/predict")
def predict_segment(customer: Customer):

    # converting incoming customer data into a dataframe
    data = pd.DataFrame([customer.model_dump()])[features]

    # same transformations used when the model was trained: log, then scale
    scaled = scaler.transform(np.log1p(data))

    # generate a prediction
    cluster = int(model.predict(scaled)[0])
    segment = segment_names[cluster]

    return {
        "cluster": cluster,
        "segment": segment,
        "description": SEGMENT_INFO[segment]["description"],
        "action": SEGMENT_INFO[segment]["action"]
    }
