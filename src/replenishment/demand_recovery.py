"""P1: Stockout-censored latent demand recovery (intraday profile + LightGBM hybrid).

Every recovery method enforces two invariants:
  1. Uncensored hours (`status == 0`) are left completely unchanged.
  2. Censored hours (`status == 1`) satisfy `recovered >= observed` so partial-hour
     sales recorded during stockouts are preserved as lower bounds, never erased.

All estimators are trained strictly on in-stock observations from dates prior to
the evaluation window (zero look-ahead leakage).
"""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd


def _normalize_profile(vec: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    s = float(np.sum(vec))
    if s <= 1e-12:
        return fallback.copy()
    return vec / s


@dataclass
class IntradayProfileImputer:
    """Hierarchical empirical-Bayes intraday share profile imputer."""

    min_instock_share: float = 0.15
    max_scale_ratio: float = 5.0
    cat_shrink_k: float = 200.0
    prod_shrink_k: float = 100.0
    series_shrink_k: float = 25.0

    # Fitted state (populated by fit())
    global_profile_: np.ndarray | None = None
    cat_profiles_: dict[int, np.ndarray] | None = None
    prod_profiles_: dict[int, np.ndarray] | None = None
    series_profiles_: dict[tuple[int, int], np.ndarray] | None = None
    global_daily_mean_: float = 0.0
    prod_daily_mean_: dict[int, float] | None = None
    series_daily_mean_: dict[tuple[int, int], float] | None = None

    def fit(self, df: pd.DataFrame) -> "IntradayProfileImputer":
        """Fit hourly shares strictly on in-stock observations (`status == 0`)."""
        hs = np.vstack(df["hours_sale"].to_numpy())
        st = np.vstack(df["hours_stock_status"].to_numpy())
        in_stock = (st == 0).astype(np.float64)
        masked_sales = hs * in_stock

        # Compute global in-stock hourly mean -> normalize to share profile
        g_cnt = np.maximum(in_stock.sum(axis=0), 1.0)
        g_mean_hr = masked_sales.sum(axis=0) / g_cnt
        uniform = np.full(24, 1.0 / 24.0, dtype=np.float64)
        g_prof = _normalize_profile(g_mean_hr, uniform)
        self.global_profile_ = g_prof

        # Fully in-stock days for daily mean fallback
        full_in = st[:, 6:22].sum(axis=1) == 0
        self.global_daily_mean_ = float(df.loc[full_in, "sale_amount"].mean()) if full_in.any() else float(g_mean_hr.sum())

        # Helper to build shrunk profiles by group key
        cat_profiles: dict[int, np.ndarray] = {}
        cats = df["first_category_id"].to_numpy()
        for cid in np.unique(cats):
            m = cats == cid
            cnt = in_stock[m].sum(axis=0)
            s_sum = masked_sales[m].sum(axis=0)
            n_eff = float(cnt.mean())
            local_mean = np.divide(s_sum, np.maximum(cnt, 1.0))
            local_prof = _normalize_profile(local_mean, g_prof)
            w = n_eff / (n_eff + self.cat_shrink_k)
            cat_profiles[int(cid)] = _normalize_profile(w * local_prof + (1.0 - w) * g_prof, g_prof)
        self.cat_profiles_ = cat_profiles

        prod_profiles: dict[int, np.ndarray] = {}
        prod_daily: dict[int, float] = {}
        prods = df["product_id"].to_numpy()
        prod_cat_map = df.groupby("product_id")["first_category_id"].first().to_dict()
        for pid in np.unique(prods):
            m = prods == pid
            parent = cat_profiles.get(int(prod_cat_map[int(pid)]), g_prof)
            cnt = in_stock[m].sum(axis=0)
            s_sum = masked_sales[m].sum(axis=0)
            n_eff = float(cnt.mean())
            local_mean = np.divide(s_sum, np.maximum(cnt, 1.0))
            local_prof = _normalize_profile(local_mean, parent)
            w = n_eff / (n_eff + self.prod_shrink_k)
            prod_profiles[int(pid)] = _normalize_profile(w * local_prof + (1.0 - w) * parent, parent)
            fi = m & full_in
            if fi.any():
                prod_daily[int(pid)] = float(df["sale_amount"].to_numpy()[fi].mean())
            else:
                prod_daily[int(pid)] = self.global_daily_mean_
        self.prod_profiles_ = prod_profiles
        self.prod_daily_mean_ = prod_daily

        series_profiles: dict[tuple[int, int], np.ndarray] = {}
        series_daily: dict[tuple[int, int], float] = {}
        stores = df["store_id"].to_numpy()
        sales_arr = df["sale_amount"].to_numpy(dtype=np.float64)
        temp = pd.DataFrame({"store_id": stores, "product_id": prods})
        for (sid, pid), idx in temp.groupby(["store_id", "product_id"]).groups.items():
            ii = np.asarray(idx)
            parent = prod_profiles.get(int(pid), g_prof)
            cnt = in_stock[ii].sum(axis=0)
            s_sum = masked_sales[ii].sum(axis=0)
            n_eff = float(cnt.mean())
            local_mean = np.divide(s_sum, np.maximum(cnt, 1.0))
            local_prof = _normalize_profile(local_mean, parent)
            w = n_eff / (n_eff + self.series_shrink_k)
            series_profiles[(int(sid), int(pid))] = _normalize_profile(
                w * local_prof + (1.0 - w) * parent, parent
            )
            fi = full_in[ii]
            if fi.any():
                series_daily[(int(sid), int(pid))] = float(sales_arr[ii][fi].mean())
            else:
                series_daily[(int(sid), int(pid))] = prod_daily.get(int(pid), self.global_daily_mean_)
        self.series_profiles_ = series_profiles
        self.series_daily_mean_ = series_daily
        return self

    def get_profile(self, store_id: int, product_id: int, first_category_id: int) -> np.ndarray:
        assert self.global_profile_ is not None
        assert self.series_profiles_ is not None and self.prod_profiles_ is not None and self.cat_profiles_ is not None
        key = (int(store_id), int(product_id))
        if key in self.series_profiles_:
            return self.series_profiles_[key]
        if int(product_id) in self.prod_profiles_:
            return self.prod_profiles_[int(product_id)]
        if int(first_category_id) in self.cat_profiles_:
            return self.cat_profiles_[int(first_category_id)]
        return self.global_profile_

    def get_daily_fallback(self, store_id: int, product_id: int) -> float:
        assert self.series_daily_mean_ is not None and self.prod_daily_mean_ is not None
        key = (int(store_id), int(product_id))
        if key in self.series_daily_mean_:
            return self.series_daily_mean_[key]
        return self.prod_daily_mean_.get(int(product_id), self.global_daily_mean_)

    def impute_row(
        self,
        observed_hours: np.ndarray,
        stock_status: np.ndarray,
        store_id: int,
        product_id: int,
        first_category_id: int,
        causal_daily_prior: float | None = None,
    ) -> np.ndarray:
        """Recover censored hours for a single store-product-day."""
        obs = np.asarray(observed_hours, dtype=np.float64)
        st = np.asarray(stock_status, dtype=np.int32)
        out = obs.copy()
        oos_mask = st == 1
        if not oos_mask.any():
            return out

        prof = self.get_profile(store_id, product_id, first_category_id)
        in_mask = ~oos_mask
        w_in = float(prof[in_mask].sum())
        prior_total = (
            float(causal_daily_prior)
            if causal_daily_prior is not None and np.isfinite(causal_daily_prior) and causal_daily_prior >= 0
            else self.get_daily_fallback(store_id, product_id)
        )

        if w_in >= self.min_instock_share:
            s_in = float(obs[in_mask].sum())
            raw_daily_est = s_in / w_in
            cap = max(prior_total * self.max_scale_ratio, s_in * 2.0, 0.5)
            d_hat = min(raw_daily_est, cap)
        else:
            d_hat = prior_total

        imputed_vals = np.maximum(obs[oos_mask], d_hat * prof[oos_mask])
        out[oos_mask] = imputed_vals
        return out


# Categorical & numeric feature list for the LightGBM hourly demand imputer.
# Intentionally excludes weather (not a forecast) and same-day sales (would leak!).
LGBM_CAT_FEATURES = ["city_id", "store_id", "first_category_id", "second_category_id", "product_id"]
LGBM_NUM_FEATURES = [
    "hour",
    "dow",
    "holiday_flag",
    "activity_flag",
    "discount",
    "series_daily_prior",
    "series_hour_share",
    "series_hour_prior",
]
LGBM_FEATURES = LGBM_CAT_FEATURES + LGBM_NUM_FEATURES


@dataclass
class LGBMHourlyImputer:
    """LightGBM hourly demand imputer with optional empirical-Bayes same-day scaling.

    - `mode="direct"`: Uses LightGBM's predicted E[y(h)] directly for OOS hours.
    - `mode="hybrid"`: Uses LightGBM's predicted hourly curve mu_hat[0..23] and rescales
      by the shrunk observed-vs-expected ratio on *unmasked in-stock* hours of the same day.
    """

    max_scale_ratio: float = 5.0
    shrink_strength: float = 0.25
    random_state: int = 42
    n_estimators: int = 200
    learning_rate: float = 0.05
    num_leaves: int = 31

    model_: lgb.LGBMRegressor | None = None
    profile_helper_: IntradayProfileImputer | None = None

    def _build_feature_matrix(
        self,
        df: pd.DataFrame,
        hours: np.ndarray,
    ) -> pd.DataFrame:
        assert self.profile_helper_ is not None
        n = len(df)
        dt_parsed = pd.to_datetime(df["dt"])
        dow = dt_parsed.dt.dayofweek.to_numpy(dtype=np.int32)

        sids = df["store_id"].to_numpy(dtype=np.int64)
        pids = df["product_id"].to_numpy(dtype=np.int64)
        cids = df["first_category_id"].to_numpy(dtype=np.int64)

        daily_priors = np.empty(n, dtype=np.float64)
        hour_shares = np.empty(n, dtype=np.float64)
        for i in range(n):
            prof = self.profile_helper_.get_profile(int(sids[i]), int(pids[i]), int(cids[i]))
            daily_priors[i] = self.profile_helper_.get_daily_fallback(int(sids[i]), int(pids[i]))
            hour_shares[i] = float(prof[int(hours[i])])

        feat = pd.DataFrame(
            {
                "city_id": df["city_id"].to_numpy(dtype=np.int64),
                "store_id": sids,
                "first_category_id": cids,
                "second_category_id": df["second_category_id"].to_numpy(dtype=np.int64),
                "product_id": pids,
                "hour": hours.astype(np.int32),
                "dow": dow,
                "holiday_flag": df["holiday_flag"].to_numpy(dtype=np.int32),
                "activity_flag": df["activity_flag"].to_numpy(dtype=np.int32),
                "discount": df["discount"].to_numpy(dtype=np.float64),
                "series_daily_prior": daily_priors,
                "series_hour_share": hour_shares,
                "series_hour_prior": daily_priors * hour_shares,
            }
        )
        for col in LGBM_CAT_FEATURES:
            feat[col] = feat[col].astype("category")
        return feat

    def fit(self, train_df: pd.DataFrame, max_train_samples: int = 250_000) -> "LGBMHourlyImputer":
        """Train LightGBM strictly on in-stock hourly cells (`status == 0`)."""
        self.profile_helper_ = IntradayProfileImputer().fit(train_df)

        hs = np.vstack(train_df["hours_sale"].to_numpy())
        st = np.vstack(train_df["hours_stock_status"].to_numpy())
        row_idx, hr_idx = np.where(st == 0)
        y = hs[row_idx, hr_idx].astype(np.float64)

        if len(y) > max_train_samples:
            rng = np.random.default_rng(self.random_state)
            pick = rng.choice(len(y), size=max_train_samples, replace=False)
            row_idx = row_idx[pick]
            hr_idx = hr_idx[pick]
            y = y[pick]

        expanded_df = train_df.iloc[row_idx].reset_index(drop=True)
        X = self._build_feature_matrix(expanded_df, hr_idx)

        model = lgb.LGBMRegressor(
            objective="tweedie",
            tweedie_variance_power=1.2,
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            min_child_samples=50,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=self.random_state,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(X, y, categorical_feature=LGBM_CAT_FEATURES)
        self.model_ = model
        return self

    def predict_hourly_matrix(self, df: pd.DataFrame) -> np.ndarray:
        """Predict expected hourly demand matrix of shape (len(df), 24)."""
        assert self.model_ is not None and self.profile_helper_ is not None
        n = len(df)
        if n == 0:
            return np.zeros((0, 24), dtype=np.float64)

        # Preserve training category levels so LightGBM aligns categories safely
        dt_parsed = pd.to_datetime(df["dt"])
        dow = dt_parsed.dt.dayofweek.to_numpy(dtype=np.int32)
        sids = df["store_id"].to_numpy(dtype=np.int64)
        pids = df["product_id"].to_numpy(dtype=np.int64)
        cids = df["first_category_id"].to_numpy(dtype=np.int64)

        profs = np.vstack(
            [self.profile_helper_.get_profile(int(s), int(p), int(c)) for s, p, c in zip(sids, pids, cids)]
        )
        daily_priors = np.array(
            [self.profile_helper_.get_daily_fallback(int(s), int(p)) for s, p in zip(sids, pids)],
            dtype=np.float64,
        )

        # Repeat each row 24 times for batched prediction
        rep = np.repeat(np.arange(n), 24)
        hrs = np.tile(np.arange(24, dtype=np.int32), n)
        shares = profs.reshape(-1)
        priors_rep = daily_priors[rep]

        feat = pd.DataFrame(
            {
                "city_id": df["city_id"].to_numpy(dtype=np.int64)[rep],
                "store_id": sids[rep],
                "first_category_id": cids[rep],
                "second_category_id": df["second_category_id"].to_numpy(dtype=np.int64)[rep],
                "product_id": pids[rep],
                "hour": hrs,
                "dow": dow[rep],
                "holiday_flag": df["holiday_flag"].to_numpy(dtype=np.int32)[rep],
                "activity_flag": df["activity_flag"].to_numpy(dtype=np.int32)[rep],
                "discount": df["discount"].to_numpy(dtype=np.float64)[rep],
                "series_daily_prior": priors_rep,
                "series_hour_share": shares,
                "series_hour_prior": priors_rep * shares,
            }
        )
        train_cats = self.model_.booster_.pandas_categorical
        for i, col in enumerate(LGBM_CAT_FEATURES):
            feat[col] = pd.Categorical(feat[col], categories=train_cats[i])

        preds = np.clip(self.model_.predict(feat), 0.0, None)
        return preds.reshape(n, 24)

    def impute_batch(
        self,
        observed_hours_mat: np.ndarray,
        stock_status_mat: np.ndarray,
        pred_hours_mat: np.ndarray,
        hybrid_scale: bool = True,
    ) -> np.ndarray:
        """Apply direct or hybrid same-day rescaled imputation while respecting floors."""
        out = observed_hours_mat.astype(np.float64).copy()
        n = out.shape[0]
        for i in range(n):
            st = stock_status_mat[i]
            oos = st == 1
            if not oos.any():
                continue
            mu = pred_hours_mat[i]
            if hybrid_scale:
                in_m = ~oos
                mu_in = float(mu[in_m].sum())
                mu_tot = float(mu.sum())
                alpha = (mu_in / mu_tot) if mu_tot > 1e-12 else 0.0
                if mu_in > 1e-6:
                    raw_r = float(out[i, in_m].sum()) / mu_in
                    raw_r = float(np.clip(raw_r, 0.0, self.max_scale_ratio))
                    # Empirical-Bayes shrinkage toward 1.0 when few demand hours are observed
                    weight = alpha / (alpha + self.shrink_strength)
                    scale = weight * raw_r + (1.0 - weight) * 1.0
                else:
                    scale = 1.0
            else:
                scale = 1.0
            out[i, oos] = np.maximum(out[i, oos], mu[oos] * scale)
        return out
