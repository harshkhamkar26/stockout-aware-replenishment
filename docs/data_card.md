# Data Card — FreshRetailNet-50K (Primary Candidate)

## Provenance & License

| Attribute | FreshRetailNet-50K (Primary) | FreshRetailNet-LT (Inspected Metadata + Eval Sample) |
|---|---|---|
| **Repository** | `https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K` | `https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-LT` |
| **Developer** | Dingdong-Inc | Dingdong-Inc |
| **License** | CC BY 4.0 | CC BY 4.0 |
| **Release Date** | 2025-05-08 (v1.0; repo modified 2026-10-09) | 2026-02-02 (v1.0; repo modified 2026-10-09) |
| **Access Date (UTC)** | 2026-12-28 | 2026-12-28 |
| **Technical Report** | https://arxiv.org/abs/2505.16319 | Listed as "will be posted later" on HF card |
| **Format & Size** | Parquet: `train.parquet` (106.44 MB), `eval.parquet` (8.44 MB) | Parquet: `train.parquet` (315.40 MB), `eval.parquet` (2.01 MB) |
| **SHA-256 Manifest** | Recorded in [data/audits/download_manifest.json](../data/audits/download_manifest.json) | Eval sample SHA-256 recorded in same manifest |
| **Gated?** | No | No |

## Scale & Coverage (Measured from Downloaded Files)

### FreshRetailNet-50K
- **Train split:** 4,500,000 rows · 50,000 store-product series · 90 days (`2024-03-28` to `2024-06-25`)
- **Eval split:** 350,000 rows · 50,000 store-product series · 7 days (`2024-06-26` to `2024-07-02`)
- **Entities:** 18 cities · 898 stores · 7 management groups · 32 first / 84 second / 233 third categories · 865 products
- **Temporal separation:** Strict (`train max = 2024-06-25 < eval min = 2024-06-26`); 100% series overlap (50,000 / 50,000).
- **Stockout rate (6:00–22:00):** 20.03% of hourly cells in train (18.11% in eval); 44.27% of train store-product-days have ≥ 1 stockout hour.

### FreshRetailNet-LT (eval split only inspected)
- **Train split (from HF card):** 7,869,549 rows · >20K series · 1,057 stores · 576 SKUs (not downloaded yet)
- **Eval split (inspected):** 70,000 rows · 10,000 series · 7 days (`2025-07-14` to `2025-07-20`) · 18 cities · 982 stores · 287 products
- **Stockout rate (6:00–22:00):** 19.47% of hourly cells; 48.88% of days have ≥ 1 stockout hour.
- **Data quality note:** `frnlt_eval` passed all structural validation checks with zero `discount <= 0` and zero `discount > 1` rows.

## Why Start with FreshRetailNet-50K (and When to Revisit LT)

- **Strengths of 50K:** Smaller (115 MB total), published peer-reviewed technical report (`arXiv:2505.16319`), exact 90+7 day balanced panel (every series has all 90 train days), ideal for fast iteration on Phases 1–4.
- **Strength of LT:** Much longer history (roughly 1+ year depending on series count), which would unlock annual seasonality and drift testing over real seasonal transitions. Consider LT in Phase 5 or as a robustness check once the FRN-50K pipeline is validated.

## Known Limitations & Biases

1. **Globally normalized quantities:** `sale_amount` and `hours_sale` are multiplied by an undisclosed constant. Train mean daily sale is `0.9986` (`min_positive = 0.06`, median `0.70`). True physical unit counts and currency margins are unknown.
2. **Short horizon (90 days):** Spring to early summer 2024 only. Annual seasonality cannot be learned. Eval week (`2024-06-26` to `2024-07-02`) is warmer (`29.0°C` vs `22.3°C` train mean) and has **+19.5% higher mean daily sales** (`1.193` vs `0.999`).
3. **Single platform:** Represents one fresh-retail online/fulfillment platform in China; findings do not generalize to all grocery retail.
4. **No supply-side or financial fields:** Missing unit costs, selling prices, spoilage costs, shelf life, supplier lead times, stock on hand, and open purchase orders. All must be modeled as explicit simulation assumptions ([assumptions.md](assumptions.md)).
5. **No stockout-free series:** Every one of the 50,000 series has ≥ 5 stockout days in train (minimum stockout-day rate = `5.56%`, median = `42.22%`). Artificial-censoring backtests must therefore operate on *fully in-stock day windows*, not stockout-free series.
6. **Sentinel/anomaly records found during audit:**
   - `discount == 0.0` appears in 16,039 train rows (0.36%) and 1,300 eval rows (0.37%), concentrated in `product_id` `267` and `589` (`management_group_id = 6`, `first_category_id = 21`) with mean daily sales **15× higher** (`14.48` vs `0.95`). Likely free/accessory/sentinel items; document and exclude from cost-sensitive benchmarks (or analyze separately).
   - `discount > 1.0` appears in 34 train rows (max `1.088`, April 2024).
   - `precpt` is `> 0` on 99.81% of train rows (and 100% of eval rows), meaning it is likely transformed/smoothed rather than raw zero-inflated rainfall.
   - Partial-hour stockouts exist: `2.88%` of `hours_stock_status == 1` cells in train (`3.13%` in eval, `6.15%` in LT eval) still have `hours_sale > 0`.
