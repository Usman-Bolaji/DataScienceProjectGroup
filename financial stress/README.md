# 📊 Predicting Short-Term Customer Liquidity Stress (`liquidity_stress_next_30d`)

An end-to-end machine learning and behavioral analytics pipeline designed to predict whether a mobile wallet / telecom customer will experience a short-term cash crunch over the next 30 days using 6 months of longitudinal transaction history.

---

## 🎯 Business Problem & Objective
Financial distress rarely happens overnight—it leaves clear behavioral footprints weeks in advance, such as accelerating wallet balance depletion, shrinking cash runway, fragmented micro-withdrawals, and skipped utility/merchant bills.

* **Objective:** Predict calibrated 30-day liquidity stress probabilities (`0.0` to `1.0`) across **30,000 test customers** trained on **40,000 historical customers** (184 raw behavioral and demographic features).
* **Primary Evaluation Metric:** **Log Loss** (measuring probability calibration accuracy) alongside **ROC-AUC** (measuring risk ranking discrimination).

---

## 📂 Repository Structure

```text
├── exploratory_data_analysis.ipynb   # Target imbalance, 6-month trajectory checks & segment risk visuals
├── findings and features.ipynb       # Behavioral insight extraction & feature engineering rationale
├── model_training.ipynb              # 5-Fold Stratified CV, V4/V5 iterations, model blending & evaluation plots
├── submission_blend_v5.csv           # Final calibrated test predictions (30,000 rows, 0 missing values)
└── README.md                         # Project documentation and executive summary
```

---

## 🔍 Key Exploratory & Behavioral Findings

1. **Chronological Timeline Verification (`M6` → `M1`):** Correlation and balance-trajectory checks confirmed that **`m6`** represents the oldest historical month and **`m1`** represents the most recent month immediately preceding the 30-day prediction window.
2. **Class Imbalance (`15.0%` Stress Base Rate):** Exactly **15.0%** of customers experience `liquidity_stress_next_30d`, justifying **5-Fold Stratified Cross-Validation** and probability-based evaluation metrics over naive accuracy.
3. **4× Risk Multiplier from Sharp Balance Depletion:** Customers whose recent 3-month daily balance (`M1–M3`) dropped sharply relative to their prior 3-month baseline (`M4–M6`) experienced a **~37.3% stress rate**—more than **4× higher** than stable or growing accounts (`~8–9%`).
4. **Segment & Earning Pattern Vulnerability:** Irregular income earners and specific customer segments carry substantially higher baseline stress rates than regular salaried cohorts, making relative cash-flow ratios far more predictive than raw wallet balances alone.

---

## 🛠️ Feature Engineering Highlights (`V4` → `V5`)

Transforming 184 raw monthly columns into domain-specific cash-flow velocity and survival signals drove our largest model gains:

* **Liquidity Depletion & Surge Ratios:** `bal_surge_m4_m6_vs_m1_m3`, `inflow_surge_m4_m6`, and interaction terms (`v5_combined_surge_product`, `v5_bal_vs_inflow_surge_gap`).
* **Net Cash Flow & Burn Velocity:** `v5_recent_net_cashflow`, `v5_recent_inflow_outflow_ratio`, and `v5_net_cashflow_shift`.
* **Cash Runway & Survival Metrics:** `m1_m3_runway` and `v5_runway_distress_score` measuring how many days a user's balance can sustain their current outflow rate.
* **Bill-Skipping & Withdrawal Pressure:** `v5_paybill_burden_ratio`, `v5_paybill_drop_ratio`, and `v5_recent_inflow_to_past_withdraw` capturing when customers cut essential bills or rely heavily on cash-outs.

*(Four of the top five strongest predictors in the final CatBoost V5 model came directly from the engineered V5 feature set.)*

---

## 📈 Iterative Modeling & Validation Results

All models were trained and evaluated out-of-fold using an identical **5-Fold Stratified Cross-Validation** scheme (`random_state=42`) to prevent data leakage.

| Iteration | Model & Feature Set | 5-Fold OOF Log Loss | 5-Fold ROC-AUC | Key Takeaway |
| :--- | :--- | :---: | :---: | :--- |
| **V4 Baseline** | CatBoost (`99` aggregated 3M vs. 6M features) | `0.23777` | `0.91529` | Strong categorical & baseline performance |
| **V4 Single Alt** | LightGBM (`99` V4 features) | `0.24069` | — | Diverse tree structure for ensembling |
| **V4 Optimal Blend** | `79.0%` CatBoost + `21.0%` LightGBM (Scipy-optimized) | `0.23762` | `0.91558` | Ensembling reduced variance over single models |
| **V5 CatBoost** | CatBoost + V5 Cash-Flow & Bill-Burden Ratios | `0.23573` | — | Single model beat entire V4 ensemble (`-0.00189`) |
| **V5 LightGBM** | LightGBM + V5 Cash-Flow & Bill-Burden Ratios | `0.23782` | — | `+0.00287` Log Loss gain from V5 features |
| **V5 Final Blend** | **`78.1%` CatBoost V5 + `21.9%` LightGBM V5** | **`0.23554`** | **`0.91655`** | **Best overall score & sharp calibration (`0.1521` test mean)** |

---

## 💡 Strategic Recommendations for Product & Risk Teams

1. **Trigger Early-Warning Alerts on Balance Velocity:** Flag accounts whose recent 3-month daily balance drops by **35%+** compared to their prior 3-month average—even if their absolute balance is not yet zero.
2. **Target "Active Telecom, Low Wallet" Users for Micro-Credit:** Customers maintaining high telecom spend (`arpu`) and high 90-day network activity despite a recent inflow-to-outflow squeeze are strong candidates for low-risk nano-loans or overdraft protection.
3. **Use Calibrated Risk Tiers:** Because the final ensemble closely tracks the ideal probability calibration diagonal (test mean `0.1521` vs. historical `0.1500`), risk teams can set automated intervention tiers directly from the predicted probability scores.

---

## ⚙️ Tech Stack
* **Data Manipulation & Numerics:** `Python`, `pandas`, `numpy`, `scipy`
* **Modeling & Validation:** `CatBoost`, `LightGBM`, `XGBoost`, `scikit-learn`
* **Visualization:** `matplotlib`, `seaborn`
