import numpy as np
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from src.config import RANDOM_STATE
from src.preprocessing import build_preprocessor


def get_base_models(strategy: str = "balanced") -> dict:
    """
    strategy:
      - 'unweighted': default class priors/weights
      - 'balanced': class_weight='balanced' (uniform priors for GNB)
      - 'oversampled': unweighted estimator paired with RandomOverSampler inside CV fold
    """
    use_balanced = strategy == "balanced"

    return {
        "GaussianNB": GaussianNB(
            priors=np.ones(10) / 10.0 if use_balanced else None
        ),
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced" if use_balanced else None,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "DecisionTree": DecisionTreeClassifier(
            max_depth=20,
            min_samples_leaf=5,
            class_weight="balanced" if use_balanced else None,
            random_state=RANDOM_STATE,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=150,
            max_depth=25,
            min_samples_leaf=2,
            class_weight="balanced" if use_balanced else None,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def build_model_pipeline(model_name: str, feature_cols: list[str], strategy: str = "balanced") -> ImbPipeline:
    estimator = get_base_models(strategy=strategy)[model_name]
    steps = [("preprocess", build_preprocessor(feature_cols))]

    if strategy == "oversampled":
        # Cap minority oversampling at 5,000 samples per rare class to avoid memory bloat & overfitting
        sampling_strategy = {
            "Worms": 5000,
            "Shellcode": 5000,
            "Backdoor": 5000,
            "Analysis": 5000,
        }
        steps.append(
            (
                "sampler",
                RandomOverSampler(
                    sampling_strategy=sampling_strategy,
                    random_state=RANDOM_STATE,
                ),
            )
        )

    steps.append(("clf", estimator))
    return ImbPipeline(steps=steps)