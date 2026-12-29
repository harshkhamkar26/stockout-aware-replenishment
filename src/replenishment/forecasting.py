"""Strictly causal daily feature engineering and LightGBM quantile/point forecasting."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

QUANTILES: tuple[float, ...] = (0.10, 0.25, 0.50, 0.75, 0.90)

CAT_FEATURES = ["city_id", "store_id", "first_category_id", "second_category_id", "product_id"]
NUM_FEATURES = [
    "dow",
    "is_weekend",
    "holiday_flag",
    "activity_flag",
    "discount",
    "lag_1",
    "lag_7",
    "lag_14",
    "roll_mean_7",
    "roll_std_7",
    "roll_mean_14",
    "roll_std_14",
    "roll_mean_28",
    "censored_rate_7",
]
ALL_FEATURES = CAT_FEATURES + NUM_FEATURES


def build_daily_features(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    """Build strictly causal daily lag/rolling features per (store_id, product_id).

    Every lag and rolling statistic uses `shift(1)` so features on row `t` depend
    ONLY on target values from dates `<= t - 1`. Weather covariates are excluded
    (observed weather is not a forecast).
    """
    work = df.sort_values(["store_id", "product_id", "dt"]).reset_index(drop=True).copy()
    dt_parsed = pd.to_datetime(work["dt"])
    work["dow"] = dt_parsed.dt.dayofweek.astype(np.int32)
    work["is_weekend"] = (work["dow"] >= 5).astype(np.int32)
    work["was_censored_flag"] = (work["stock_hour6_22_cnt"] > 0).astype(np.float64)

    grp_y = work.groupby(["store_id", "product_id"])[target_col]
    grp_c = work.groupby(["store_id", "product_id"])["was_censored_flag"]

    # Shift strictly by >= 1 day inside each series
    work["lag_1"] = grp_y.shift(1)
    work["lag_7"] = grp_y.shift(7)
    work["lag_14"] = grp_y.shift(14)

    shifted_y = grp_y.shift(1)
    shifted_c = grp_c.shift(1)
    s_grp = work.assign(_sy=shifted_y, _sc=shifted_c).groupby(["store_id", "product_id"])

    work["roll_mean_7"] = s_grp["_sy"].transform(lambda s: s.rolling(7, min_periods=1).mean())
    work["roll_std_7"] = s_grp["_sy"].transform(lambda s: s.rolling(7, min_periods=2).std()).fillna(0.0)
    work["roll_mean_14"] = s_grp["_sy"].transform(lambda s: s.rolling(14, min_periods=1).mean())
    work["roll_std_14"] = s_grp["_sy"].transform(lambda s: s.rolling(14, min_periods=2).std()).fillna(0.0)
    work["roll_mean_28"] = s_grp["_sy"].transform(lambda s: s.rolling(28, min_periods=1).mean())
    work["censored_rate_7"] = s_grp["_sc"].transform(lambda s: s.rolling(7, min_periods=1).mean()).fillna(0.0)

    work.drop(columns=["was_censored_flag"], inplace=True)
    return work


def _prepare_X(df: pd.DataFrame, categories: list[np.ndarray] | None = None) -> pd.DataFrame:
    X = df[ALL_FEATURES].copy()
    if categories is None:
        for c in CAT_FEATURES:
            X[c] = X[c].astype("category")
    else:
        for i, c in enumerate(CAT_FEATURES):
            X[c] = pd.Categorical(X[c], categories=categories[i])
    return X


def enforce_quantile_monotonicity(q_mat: np.ndarray) -> np.ndarray:
    """Clip non-negative and sort across quantile columns to prevent crossing."""
    return np.sort(np.clip(np.asarray(q_mat, dtype=np.float64), 0.0, None), axis=1)


def fit_and_predict_lgbm_quantiles(
    train_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    target_col: str,
    quantiles: tuple[float, ...] = QUANTILES,
    random_state: int = 42,
    n_estimators: int = 180,
    learning_rate: float = 0.05,
    num_leaves: int = 31,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit LightGBM quantile models + Tweedie point model strictly on `train_df`.

    Returns:
        (quantile_preds [N, len(quantiles)], point_preds [N]) aligned with `pred_df`.
    """
    # Require at least lag_1 to be available in training rows
    tr = train_df[train_df["lag_1"].notna()].copy()
    X_tr = _prepare_X(tr)
    y_tr = tr[target_col].to_numpy(dtype=np.float64)

    cats = [X_tr[c].cat.categories.to_numpy() for c in CAT_FEATURES]
    X_pr = _prepare_X(pred_df, categories=cats)

    q_preds = np.zeros((len(pred_df), len(quantiles)), dtype=np.float64)
    for j, q in enumerate(quantiles):
        model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=float(q),
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            min_child_samples=30,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state + j,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(X_tr, y_tr, categorical_feature=CAT_FEATURES)
        q_preds[:, j] = model.predict(X_pr)

    q_preds = enforce_quantile_monotonicity(q_preds)

    # Point model (Tweedie) for direct WAPE vs cost ranking comparison (P2)
    pt_model = lgb.LGBMRegressor(
        objective="tweedie",
        tweedie_variance_power=1.2,
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        num_leaves=num_leaves,
        min_child_samples=30,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=random_state + 99,
        n_jobs=-1,
        verbose=-1,
    )
    pt_model.fit(X_tr, y_tr, categorical_feature=CAT_FEATURES)
    pt_preds = np.clip(pt_model.predict(X_pr), 0.0, None)
    return q_preds, pt_preds
