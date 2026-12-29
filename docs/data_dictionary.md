# Data Dictionary & Leakage Classification — FreshRetailNet-50K

Exact schema verified against downloaded `data/raw/frn50k/train.parquet` (4,500,000 rows) and `data/raw/frn50k/eval.parquet` (350,000 rows). Same 19 columns exist in `FreshRetailNet-LT`.

## Leakage Rules at Decision Time

Suppose a replenishment decision is made for target day `t` using information available up to the end of day `t-1`:

- **`static_id`**: Entity/calendar identifier. Safe.
- **`historical_only`**: Realized outcome on day `t`. Safe **only** for dates `<= t-1` (never `t` or future).
- **`known_in_advance`**: Deterministically known calendar fact (e.g., holidays). Safe for day `t`.
- **`known_in_advance_with_assumption`**: Treated as planned in advance (e.g., scheduled discount/promo). Must be labeled as an assumption because execution changes can occur.
- **`weather_proxy_caution`**: Observed daily weather, **not** an issued forecast. Do **not** use future/target-day values in primary models; only allow in clearly labeled "oracle weather" upper-bound comparisons.

## Field Reference

| Field | Dtype | Description | Leakage Class | Audit Notes (FRN-50K Train) |
|---|---|---|---|---|
| `city_id` | `int64` | Encoded city identifier | `static_id` | 18 unique values; 0 nulls |
| `store_id` | `int64` | Encoded store/warehouse identifier | `static_id` | 898 unique values; 0 nulls |
| `management_group_id` | `int64` | Top product hierarchy level | `static_id` | 7 unique values; 0 nulls |
| `first_category_id` | `int64` | Product category level 1 | `static_id` | 32 unique values; 0 nulls |
| `second_category_id` | `int64` | Product category level 2 | `static_id` | 84 unique values; 0 nulls |
| `third_category_id` | `int64` | Product category level 3 | `static_id` | 233 unique values; 0 nulls |
| `product_id` | `int64` | Encoded perishable SKU identifier | `static_id` | 865 unique values; 0 nulls |
| `dt` | `string` | Calendar date (`YYYY-MM-DD`) | `static_id` | 90 dates (`2024-03-28` to `2024-06-25`); primary key with `(store_id, product_id)` has 0 duplicates |
| `sale_amount` | `float64` | Daily sales quantity after global normalization (undisclosed multiplier) | `historical_only` | Min `0.0`, p10 `0.2`, median `0.7`, mean `0.999`, p90 `2.0`, p99 `5.8`, max `44.9`; `4.46%` zeros |
| `hours_sale` | `Sequence(float64)` | Length-24 hourly normalized sales (`0`–`23`) | `historical_only` | Length verified = 24; 0 negatives; sums match `sale_amount` within `7.1e-15` across 50K sample |
| `stock_hour6_22_cnt` | `int32` | Count of out-of-stock hours in `[6, 22)` | `historical_only` | Range `0`–`16`; mean `3.18`; `44.27%` of days `> 0`; `4.04%` full-day stockout (`== 16`) |
| `hours_stock_status` | `Sequence(int32)` | Length-24 binary indicator (`1` = out-of-stock, `0` = in-stock) | `historical_only` | Length verified = 24; values strictly `{0, 1}`; slice `[6:22].sum()` matches `stock_hour6_22_cnt` exactly; `2.88%` of `1` cells have `hours_sale > 0` (partial-hour censoring) |
| `discount` | `float64` | Discount multiplier (`1.0` = no discount, `0.9` = 10% off) | `known_in_advance_with_assumption` | `51.45%` `< 1.0`; median `0.989`; **anomalies:** `16,039` rows `== 0.0` (mostly SKUs `267`/`589`), `34` rows `> 1.0` (max `1.088`) |
| `holiday_flag` | `int32` | Holiday / weekend indicator (`0`/`1`) | `known_in_advance` | `34.44%` positive in train (`28.57%` in eval = 2/7 days, matching weekends) |
| `activity_flag` | `int32` | Promotional activity indicator (`0`/`1`) | `known_in_advance_with_assumption` | `37.84%` positive in train (`32.97%` in eval) |
| `precpt` | `float64` | Total precipitation covariate | `weather_proxy_caution` | Min `0.0`, median `2.30`, mean `3.70`, p99 `16.44`, max `42.5`; **`99.81%` > 0** (likely transformed/non-raw mm) |
| `avg_temperature` | `float64` | Daily average temperature (°C) | `weather_proxy_caution` | Train: `12.06`–`30.88°C` (mean `22.28°C`); Eval: `26.40`–`32.29°C` (mean `29.01°C`) |
| `avg_humidity` | `float64` | Daily average relative humidity (%) | `weather_proxy_caution` | Present, 0 nulls |
| `avg_wind_level` | `float64` | Daily average wind force level | `weather_proxy_caution` | Present, 0 nulls |

## Hierarchical Structure

- **Location:** `city_id > store_id`
- **Product:** `management_group_id > first_category_id > second_category_id > third_category_id > product_id`

## Automated Validation

Implemented in [src/replenishment/data_loader.py](../src/replenishment/data_loader.py) (`validate_dataframe`, `check_feature_leakage`) and unit-tested in [tests/test_data_validation.py](../tests/test_data_validation.py).
