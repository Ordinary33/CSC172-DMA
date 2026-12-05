import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from src.config import CAT_COLS, PROTO_MIN_FREQ


class RareProtocolGrouper(BaseEstimator, TransformerMixin):
    """Collapses infrequent 'proto' categories into 'other' using training frequencies only."""

    def __init__(self, min_freq: float = PROTO_MIN_FREQ):
        self.min_freq = min_freq

    def fit(self, X: pd.DataFrame, y=None):
        if "proto" in X.columns:
            freqs = X["proto"].value_counts(normalize=True)
            self.frequent_protos_ = set(freqs[freqs >= self.min_freq].index)
        else:
            self.frequent_protos_ = None
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        if self.frequent_protos_ is not None and "proto" in X.columns:
            X["proto"] = np.where(
                X["proto"].isin(self.frequent_protos_), X["proto"], "other"
            )
        return X


def build_preprocessor(feature_cols: list[str]) -> Pipeline:
    cat_cols = [c for c in CAT_COLS if c in feature_cols]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    num_pipeline = Pipeline(
        steps=[
            ("clip_nonneg", FunctionTransformer(lambda x: np.clip(x, 0, None), validate=False)),
            ("log1p", FunctionTransformer(np.log1p, validate=False)),
            ("scaler", StandardScaler()),
        ]
    )

    transformers = []
    if num_cols:
        transformers.append(("num", num_pipeline, num_cols))
    if cat_cols:
        transformers.append(
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_cols,
            )
        )

    return Pipeline(
        steps=[
            ("rare_proto", RareProtocolGrouper()),
            ("col_transform", ColumnTransformer(transformers=transformers)),
        ]
    )