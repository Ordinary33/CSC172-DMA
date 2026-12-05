import time
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from src.config import N_SPLITS, RANDOM_STATE, TABLES_DIR
from src.models import build_model_pipeline

MODEL_NAMES = ["GaussianNB", "LogisticRegression", "DecisionTree", "RandomForest"]


def run_imbalance_benchmark(X_train: pd.DataFrame, y_train: pd.Series) -> pd.DataFrame:
    """Experiments A & B: Compare unweighted vs. balanced vs. oversampled across all 42 features."""
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    all_features = list(X_train.columns)
    rows = []

    scoring = {
        "macro_f1": "f1_macro",
        "weighted_f1": "f1_weighted",
        "balanced_acc": "balanced_accuracy",
        "accuracy": "accuracy",
    }

    for strategy in ("unweighted", "balanced", "oversampled"):
        for model_name in MODEL_NAMES:
            print(f"[CV] Strategy={strategy:<11} | Model={model_name}")
            pipe = build_model_pipeline(model_name, all_features, strategy=strategy)
            scores = cross_validate(
                pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1
            )
            rows.append({
                "strategy": strategy,
                "model": model_name,
                "cv_macro_f1_mean": round(scores["test_macro_f1"].mean(), 4),
                "cv_macro_f1_std": round(scores["test_macro_f1"].std(), 4),
                "cv_weighted_f1_mean": round(scores["test_weighted_f1"].mean(), 4),
                "cv_balanced_acc_mean": round(scores["test_balanced_acc"].mean(), 4),
                "cv_accuracy_mean": round(scores["test_accuracy"].mean(), 4),
                "fit_time_sec": round(scores["fit_time"].mean(), 2),
            })

    df = pd.DataFrame(rows).sort_values(["model", "cv_macro_f1_mean"], ascending=[True, False])
    df.to_csv(TABLES_DIR / "cv_imbalance_benchmark.csv", index=False)
    return df


def run_feature_ablation(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    feature_sets: dict[str, list[str]],
    best_strategies: dict[str, str],
) -> pd.DataFrame:
    """Experiment C: Evaluate Top-15, Top-25, Top-35, Corr-Pruned, and All-42 features."""
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    rows = []

    for subset_name, cols in feature_sets.items():
        X_sub = X_train[cols]
        for model_name in MODEL_NAMES:
            strategy = best_strategies[model_name]
            print(f"[Ablation] Subset={subset_name:<15} | Model={model_name} ({strategy})")
            pipe = build_model_pipeline(model_name, cols, strategy=strategy)
            scores = cross_validate(
                pipe,
                X_sub,
                y_train,
                cv=cv,
                scoring={"macro_f1": "f1_macro", "balanced_acc": "balanced_accuracy"},
                n_jobs=1,
            )
            rows.append({
                "feature_subset": subset_name,
                "num_features": len(cols),
                "model": model_name,
                "strategy": strategy,
                "cv_macro_f1_mean": round(scores["test_macro_f1"].mean(), 4),
                "cv_macro_f1_std": round(scores["test_macro_f1"].std(), 4),
                "cv_balanced_acc_mean": round(scores["test_balanced_acc"].mean(), 4),
                "fit_time_sec": round(scores["fit_time"].mean(), 2),
            })

    df = pd.DataFrame(rows)
    df.to_csv(TABLES_DIR / "cv_feature_ablation.csv", index=False)
    return df


def evaluate_holdout_test(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    best_strategies: dict[str, str],
) -> tuple[pd.DataFrame, dict]:
    """Experiment D: Final single evaluation on untouched unsw_test.csv."""
    all_features = list(X_train.columns)
    class_labels = sorted(y_train.unique())
    summary_rows = []
    detailed_outputs = {}

    for model_name in MODEL_NAMES:
        strategy = best_strategies[model_name]
        print(f"[Holdout Test] Fitting {model_name} ({strategy}) on full training split...")
        pipe = build_model_pipeline(model_name, all_features, strategy=strategy)

        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        train_sec = time.perf_counter() - t0

        y_pred = pipe.predict(X_test)

        summary_rows.append({
            "model": model_name,
            "strategy": strategy,
            "test_macro_f1": round(f1_score(y_test, y_pred, average="macro"), 4),
            "test_weighted_f1": round(f1_score(y_test, y_pred, average="weighted"), 4),
            "test_balanced_acc": round(balanced_accuracy_score(y_test, y_pred), 4),
            "test_accuracy": round(accuracy_score(y_test, y_pred), 4),
            "test_macro_precision": round(precision_score(y_test, y_pred, average="macro", zero_division=0), 4),
            "test_macro_recall": round(recall_score(y_test, y_pred, average="macro", zero_division=0), 4),
            "train_time_sec": round(train_sec, 2),
        })

        report_df = pd.DataFrame(
            classification_report(y_test, y_pred, labels=class_labels, output_dict=True, zero_division=0)
        ).T
        report_df.to_csv(TABLES_DIR / f"test_report_{model_name}.csv")

        cm = confusion_matrix(y_test, y_pred, labels=class_labels, normalize="true")
        detailed_outputs[model_name] = {
            "report": report_df,
            "cm_norm": cm,
            "labels": class_labels,
        }

    summary_df = pd.DataFrame(summary_rows).sort_values("test_macro_f1", ascending=False)
    summary_df.to_csv(TABLES_DIR / "test_summary_comparison.csv", index=False)
    return summary_df, detailed_outputs