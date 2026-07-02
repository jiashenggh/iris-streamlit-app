"""
This module encapsulates model inference.
"""

import pandas as pd
from src.data_processor import preprocess
from src.model_registry import retrieve
from src.config import appconfig


def get_prediction(**kwargs):
    """
    Predict Iris flower class.
    """

    model, features = retrieve(appconfig["Model"]["name"])

    pred_df = pd.DataFrame(kwargs, index=[0])

    pred_df = preprocess(pred_df)

    prediction = model.predict(pred_df[features])

    return prediction[0]