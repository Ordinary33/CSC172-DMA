import numpy as np
import pandas as pd
from scipy.stats import kruskal
from sklearn.feature_selection import mutual_info_classif, chi2
from sklearn.preprocessing import OrdinalEncoder
from statsmodels.stats.outliers_influence import variance_inflation_factor
from src.config import CAT_COLS, RANDOM_STATE, TABLES_DIR


def run_statistical_relevance_tests(X_train: pd.DataFrame, y_train: pd.Series) -> dict:
    num_cols = [c for c in X_train.columns if c not in CAT_COLS]

    # 1. Non-parametric Kruskal-Wallis H-test across the 10 attack categories
    kw_rows = []
    for col in num_cols:
        groups = [X_train.loc[y_train == cls, col].values for cls in y_train.unique()]
        stat, p_val = kruskal(*groups)
        kw_rows.append({
            "feature": col,
            "kruskal_H": round(stat, 2),
            "p_value": p_val,
            "significant_0.05": p_val < 0.05,
        })
    kw_df = pd.DataFrame(kw_rows).sort_values("kruskal_H", ascending=False)
    kw_df.to_csv(TABLES_DIR / "kruskal_wallis_results.csv", index=False)

    # 2. Chi-Square test for categorical features
    enc = OrdinalEncoder()
    X_cat_enc = enc.fit_transform(X_train[CAT_COLS])
    chi2_stats, chi2_pvals = chi2(X_cat_enc, y_train)
    chi2_df = pd.DataFrame({
        "feature": CAT_COLS,
        "chi2_stat": np.round(chi2_stats, 2),
        "p_value": chi2_pvals,
        "significant_0.05": chi2_pvals < 0.05,
    }).sort_values("chi2_stat", ascending=False)
    chi2_df.to_csv(TABLES_DIR / "chi2_categorical_results.csv", index=False)

    # 3. Mutual Information across all 42 features
    X_mi = X_train.copy()
    X_mi[CAT_COLS] = X_cat_enc
    discrete_mask = [col in CAT_COLS for col in X_mi.columns]

    mi_scores = mutual_info_classif(
        X_mi, y_train, discrete_features=discrete_mask, random_state=RANDOM_STATE
    )
    mi_df = pd.DataFrame({
        "feature": X_mi.columns,
        "type": ["categorical" if c in CAT_COLS else "numerical" for c in X_mi.columns],
        "mutual_info": np.round(mi_scores, 5),
    }).sort_values("mutual_info", ascending=False).reset_index(drop=True)
    mi_df["rank"] = mi_df.index + 1
    mi_df.to_csv(TABLES_DIR / "mutual_information_ranking.csv", index=False)

    # 4. Variance Inflation Factor (VIF) on log1p-compressed numerical features
    X_num_log = np.log1p(X_train[num_cols].clip(lower=0))
    X_num_log = X_num_log.assign(intercept=1.0)
    vif_rows = []
    for i, col in enumerate(num_cols):
        vif_val = variance_inflation_factor(X_num_log.values, i)
        vif_rows.append({"feature": col, "VIF": round(vif_val, 2)})
    vif_df = pd.DataFrame(vif_rows).sort_values("VIF", ascending=False)
    vif_df.to_csv(TABLES_DIR / "vif_multicollinearity.csv", index=False)

    return {
        "kruskal": kw_df,
        "chi2": chi2_df,
        "mutual_info": mi_df,
        "vif": vif_df,
    }


def get_ablation_feature_sets(X_train: pd.DataFrame, mi_df: pd.DataFrame, corr_thresh: float = 0.95) -> dict:
    ranked_features = mi_df["feature"].tolist()

    # Drop one feature from any numerical pair with Spearman |rho| > corr_thresh
    num_cols = [c for c in X_train.columns if c not in CAT_COLS]
    corr_matrix = X_train[num_cols].corr(method="spearman").abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if any(upper[col] > corr_thresh)]
    pruned_features = [c for c in X_train.columns if c not in to_drop]

    return {
        "Top_15": ranked_features[:15],
        "Top_25": ranked_features[:25],
        "Top_35": ranked_features[:35],
        f"Corr_Pruned_{len(pruned_features)}": pruned_features,
        "All_42": list(X_train.columns),
    }