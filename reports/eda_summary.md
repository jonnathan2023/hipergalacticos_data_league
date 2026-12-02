# Data League 2026 — Reto 1: EDA, Data Quality & Validation Architecture

## 1. Python Environment & Installed Stack
- **Recommended Sandbox-Compatible Executable**:
  `C:\Users\ASUS\AppData\Local\Programs\Python\Python313\python.exe` (Python 3.13.5)
- **Verified Packages**:
  - `pandas 2.3.3`, `numpy 2.3.4`, `scikit-learn 1.9.1`, `scipy 1.16.3`, `statsmodels 0.14.6`
  - `lightgbm 4.7.0`, `xgboost 3.4.1`, `catboost 1.2.10`, `optuna 5.1.0`, `openpyxl 3.1.5`, `pyarrow 21.0.0`
- **Note**: `python` / `py` fail via Windows Store aliases, and `C:\Users\ASUS\anaconda3\python.exe` is blocked inside the sandbox and lacks GBDT libraries. Always invoke `C:\Users\ASUS\AppData\Local\Programs\Python\Python313\python.exe`.

---

## 2. Dataset Shapes & Schema
| File | Rows | Cols | Notes |
|---|---:|---:|---|
| `data/entrenamiento.csv` | 272,730 | 50 | `ID_REGISTRO`, `FECHA`, `TARGET`, + 47 features (May–Aug 2025) |
| `data/prueba.csv` | 68,248 | 49 | Exact same 49 non-target columns in identical order (`2025-09-30`) |
| `data/plantilla_envio.csv` | 68,248 | 2 | `ID_REGISTRO,PROBABILIDAD` — `ID_REGISTRO` matches `prueba.csv` **100% row-for-row in exact order** |

- **Metric**: **ROC-AUC** (rank-order invariant; sensitive to relative calibration across heterogeneous subpopulations if models are blended without rank/calibrated scaling).
- **Special Column Name**: `ANTIGÜEDAD_SF` has a UTF-8 **`Ü`** (with diaeresis), whereas `ANTIGUEDAD_PRIMER_DESEM_ENT` uses ASCII `U`.
- **Unit Quirk**: `PLAZO_MESES_MIN_ORI` is actually measured in **days** (`median = 730`, `max = 5,476` = 15 years), despite `MESES` in its name, whereas `PLAZO_PROM_MESES_ENT` (`median = 18.5`) and `MESES_PENDIENTES_MAX` (`median = 12.0`) are in **months**! And `ANTIGUEDAD_PRIMER_DESEM_ENT` / `MESES_VIG_CREORI_MIN` follow Oracle `MONTHS_BETWEEN` (`months + day_diff / 31`).

---

## 3. Monthly Breakdown & Diagnosis of the July 2025 (28.4%) Spike
| `FECHA` | Split | Rows | `TARGET = 1` | `TARGET` Rate | Target Meaning |
|---|---|---:|---:|---:|---|
| `2025-05-31` | Train | 67,069 | 12,177 | **18.16%** | Disbursed in Jun 2025 |
| `2025-06-30` | Train | 68,622 | 12,497 | **18.21%** | Disbursed in Jul 2025 |
| `2025-07-31` | Train (**Spike**) | 68,525 | 19,460 | **28.40%** | Spike (+10.2 pp vs May/Jun) |
| `2025-08-31` | **OOT Val** | 68,514 | 13,267 | **19.36%** | Disbursed in Sep 2025 |
| `2025-09-30` | **Test** | 68,248 | — | `?` (~18–20% est.) | Disbursed in Oct 2025 |

### Forensic Explanation of the July Spike (Crucial!)
1. **Cross-sectional feature-to-target ranking in July is CLEAN (not corrupted)**:
   Univariate ROC-AUCs on July have the **exact same sign and feature ordering** as May, June, and August — and slightly *higher* separation (`NROENT_DIR_CONSUMO_RCC_3M`: `0.6805` in Jul vs `0.6597` May / `0.6458` Jun / `0.6578` Aug; `NROENT_TOT_RCC`: `0.6664` in Jul vs `0.6407` Aug; `SOW_ENT`: `0.3651` in Jul vs `0.3831` Aug).
2. **Why July spiked to 28.4%**:
   When matching recurring clients across consecutive months (Section 4), client target persistence is:
   - `May -> Jun`: `P(y_Jun=1 | y_May=0) = 15.86%`, `P(y_Jun=1 | y_May=1) = 31.61%` (`AUC = 0.5587`)
   - `Jun -> Jul`: `P(y_Jul=1 | y_Jun=0) = 25.02%`, `P(y_Jul=1 | y_Jun=1) = 47.71%` (`AUC = 0.5605`)
   - **`Jul -> Aug`**: **`P(y_Aug=1 | y_Jul=0) = 6.05%`, `P(y_Aug=1 | y_Jul=1) = 62.58%` (`AUC = 0.8240`!)**
   Notice `0.1936 / 0.2840 = 68.2%` (~`62.6%`): July's `TARGET` effectively captures an expanded **2-month forward disbursement window (Aug + Sep)** (or a massive multi-month campaign wave overlapping September).
3. **Actionable Rules for `@model_lgbm` & `@model_xgb`**:
   - **STRICTLY FORBIDDEN**: **NEVER create a `lag_TARGET` (`y_{t-1}`) feature!** On August OOT (`Jul -> Aug`), `y_Jul` artificially leaks September disbursements (`AUC = 0.824`), which **will collapse on Test (`Aug -> Sep`)** where `y_Aug` is a normal 1-month label (`AUC ~ 0.559`)!
   - **Including July in training helps rank-order learning**, *provided* the model cannot identify which rows belong to July via drifting timestamp proxies (like raw `ANTIGÜEDAD_SF == 228`!). Still benchmark `july_weight` (`1.0`, `0.65`, `0.5`, and `exclude_july=True`) on August OOT via `get_oot_split()`.

---

## 4. `ID_REGISTRO` & Recurring Client Panel Analysis (Leakage Risk)
- **`ID_REGISTRO` (`DL1000024`–`DL9999984`)**:
  - **100% unique** across all `340,978` train + test rows (`0` overlap).
  - Numeric suffix has **zero signal** (`AUC = 0.4982` overall, `0.492–0.503` within each month; row order `AUC = 0.4989`). Do NOT use `ID_REGISTRO`.
- **HIDDEN PANEL STRUCTURE (~85% Recurring Clients!)**:
  - Even though `ID_REGISTRO` is randomized every month, **~83.5% of consecutive-month rows and 85.1% of September test rows are the exact same clients** observed across May–September!
  - Confirmed via exact balance handoff (`SALCAP_TOT_RCC(t) == SALDO_VIGENTE(t-1)` to the cent for `SOW_ENT = 100` clients, reflecting the 1-month SBS RCC reporting lag!).
  - **Validation Mandate**:
    1. **Primary Ground Truth**: Strict **Out-of-Time (OOT) validation on August 2025 (`FECHA == '2025-08-31'`, 68,514 rows)** trained on May–Jul (`204,216` rows). This mirrors `May–Aug -> Sep` (same ~84% recurring client overlap + 1-month forward step).
    2. **Secondary Multi-Month CV**: NEVER use random `StratifiedKFold` (leaks same client across folds!). Always use `GroupKFold` on `PSEUDO_CLIENT_ID` provided by `src/data_prep.py`.
    3. **Leak-Free Panel Feature Deltas (Optional Bonus)**: Pure *feature* deltas (`delta_SALDO_VIGENTE`, `delta_SOW_ENT`) do NOT use `TARGET` and show stable OOT signal (`delta_SALDO_VIGENTE` univariate `AUC = 0.530` Jun, `0.532` Jul, `0.528` Aug vs level `0.450`), if modelers wish to test them safely.

---

## 5. Missing Values, Raw `"NA"` Strings & Anomalies
### 5.1 Raw String Tokens
- **26 numeric columns** contain literal `"NA"` strings in the CSVs (not just `ANTIGUEDAD_PRIMER_DESEM_ENT` and `MONTO_DESEMBOLSADO_ENT`), while **`NIVEL_EDUCATIVO`** and **`TIPO_VIVIENDA`** use empty strings `""`. `src/data_prep.py` standardizes all of them cleanly to `NaN` / `"__MISSING__"`.

### 5.2 Exact Missingness Clusters & Target Signal
| Cluster / Feature | Train Missing | Test Missing | Total | `TARGET=1` if Missing | `TARGET=1` if Present | Interpretation |
|---|---:|---:|---:|---:|---:|---|
| **`NIVEL_EDUCATIVO`** | 3,119 (1.14%) | 838 (1.23%) | 3,957 | **23.69%** | 21.02% | Slight upward trend (1.09% May -> 1.23% Sep) |
| **`INGRESO`** | 1,547 (0.57%) | 354 (0.52%) | 1,901 | **16.22%** | 21.07% | Lower propensity when unverified/missing |
| **`NRO_DESEMBOLSOS_ENT_ULT60M`** | 1,441 (0.53%) | 293 (0.43%) | 1,734 | **12.21%** | 21.09% | Last ENT disbursement >60m ago (dormant at ENT) |
| **`PROM_INC_RCC_ULT60M`** | 281 (0.10%) | 63 (0.09%) | 344 | **3.91%** | 21.06% | **Very strong negative signal!** Zero debt growth in 60m |
| **ENT Loan-Origin Block (7 cols\*)** | 274 (0.10%) | 37 (0.05%) | 311 | **9.85%** | 21.06% | **100% identical rows** across all 7 cols! Strong negative signal |
| **`TIPO_VIVIENDA`** | 22 (0.01%) | 6 (0.01%) | 28 | **36.36%** | 21.05% | Rare missingness |
| **RCC Block (11 cols)** | 5–6 (0.002%) | 1–2 (0.003%) | 6–8 | **0.00%** | 21.05% | Matches `8.SIN CALIFICACION` |
| **Active Amortization (4 cols)** | 1 (0.000%) | 1 (0.001%) | 2 | 100.0% | 21.05% | Single row in Jul & Sep |

*\*ENT Loan-Origin 7-col block: `ANTIGUEDAD_PRIMER_DESEM_ENT`, `MONTO_DESEMBOLSADO_ENT`, `TASA_MIN_ENT`, `PLAZO_PROM_MESES_ENT`, `TASA_MAX_ENT`, `TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL`, `NRO_PRODUCTOS_ENT_ULTTOTAL`.*

### 5.3 Negative Values & Zero-Inflation
- **`AVANCE_MONTO_MAX`**: **Only column with negative values** in the entire dataset (**244** train [min `-155.22`], **56** test [min `-152.47`], total **300**). Represents loans where current balance exceeds original principal (reprogramming / capitalized interest). `TARGET=1` rate is **16.39%** when `< 0` vs **21.05%** when `>= 0`.
- **Heavy Zero-Inflation**: `PEOR_ATRASO_RCC` (97.9% zeros), `MTOUSO_TARJETA_RCC` (70.8% zeros), `NROENT_USO_TARJ_RCC` (70.8% zeros), `SALDO_CONVENIO_PROM_RCC_ULT12M` (65.0% zeros), `NROENT_DIR_CONSUMO_RCC_3M` (11.0% zeros), `SALDO_CONSUMO_PROM_RCC_ULT3M` (10.1% zeros). Log1p transforms (`np.log1p(np.maximum(x, 0))`) and explicit `> 0` indicators help linear/MLP/regularized trees.

---

## 6. Train-vs-Test (Sep 2025) Drift & Top Univariate Signals
### 6.1 Critical Drift Trap Found & Fixed: `ANTIGÜEDAD_SF` (`KS = 0.1536`!)
- Across **41 of 42 numeric features** and **all 5 categoricals**, distributions are remarkably stationary from May to September (`KS(Aug, Sep) < 0.019`, zero unseen categories in Test).
- **CRITICAL EXCEPTION — `ANTIGÜEDAD_SF`**:
  ~15.6% of all clients (~10,700 per month) hit the historical SBS RCC start-date ceiling, which advances by **`+1.0` every month**:
  - May: `max = 226` (`10,707` rows)
  - Jun: `max = 227` (`10,824` rows)
  - **Jul: `max = 228` (`10,780` rows — 28.4% spike month!)**
  - Aug: `max = 229` (`10,656` rows)
  - **Sep (Test): `max = 230` (`10,486` rows)**
  - **Why dangerous**: Raw GBDT splits on `227.5 < ANTIGÜEDAD_SF <= 228.5` act as a **month=July detector**, memorizing July's 28.4% target spike and misfiring on Aug/Sep!
  - **Fix in `src/data_prep.py`**: `clean_base_features(..., fix_antiguedad_sf_drift=True)` replaces raw `ANTIGÜEDAD_SF` in `get_feature_columns()` with `ANTIGUEDAD_SF_CAPPED` (`min(x, 225)`) + `ANTIGUEDAD_SF_AT_CAP` (`x >= 226 + MONTH_IDX`), dropping `KS(Aug, Sep)` from **`0.1536` to `0.004`**!
- **Mild Drift (`KS ~ 0.018`)**: `TASA_MAX_ENT` (median `38.0 -> 39.75`) and `TASA_MAXIMA_ACTUAL_ENT` (median `30.70 -> 31.85`) drift upward ~0.35%/month. Within-`FECHA` percentile/rank features neutralize this cleanly.

### 6.2 Top Single-Feature OOT August ROC-AUCs (Raw)
| Feature | Sign | Train AUC | Jul AUC | **Aug OOT AUC** | `KS(Aug, Sep)` |
|---|---:|---:|---:|---:|---:|
| `NROENT_DIR_CONSUMO_RCC_3M` | `+` | 0.6611 | 0.6805 | **0.6578** | 0.0091 |
| `NROENT_TOT_RCC` | `+` | 0.6462 | 0.6664 | **0.6407** | 0.0047 |
| `MTOUSO_TARJETA_RCC` | `+` | 0.6396 | 0.6550 | **0.6346** | 0.0023 |
| `NROENT_USO_TARJ_RCC` | `+` | 0.6358 | 0.6504 | **0.6309** | 0.0011 |
| `SOW_ENT` | `-` | 0.6179 | 0.6349 | **0.6169** | 0.0062 |
| `PROM_INC_RCC_ULT60M` | `-` | 0.5862 | 0.5899 | **0.5845** | 0.0033 |
| `TASA_MAXIMA_ACTUAL_ENT` | `+` | 0.5625 | 0.5662 | **0.5650** | 0.0176 |
| `SALDO_CONSUMO_PROM_RCC_ULT3M` | `+` | 0.5644 | 0.5785 | **0.5644** | 0.0024 |
| `PLAZO_MESES_MIN_ORI` | `-` | 0.5513 | 0.5461 | **0.5557** | 0.0052 |
| `SALCAP_TOT_RCC` | `+` | 0.5584 | 0.5680 | **0.5542** | 0.0036 |

**Core Domain Takeaway**: Credit appetite in the external financial system (`RCC` consumer entities, credit card usage, lower `SOW_ENT` share-of-wallet at our bank, higher interest rate at our bank, shorter remaining term) dominates propensity to take a new loan next month! External balance (`SALCAP_TOT_RCC - SALDO_VIGENTE`), non-card RCC consumer debt, debt-to-income (`SALCAP_TOT_RCC / INGRESO`), ticket/disbursement velocity, and volatility term-structure (`ULT6M / ULT12M / ULT24M / ULT60M`) are prime interaction candidates.

---

## 7. Final Submission Forensic Verification (`submissions/submission.csv`)
- **`validate_submission()`**: `valid = True`, `errors = []`
- **Format & Encoding**: UTF-8 (no BOM), `2,091,330` bytes, exact `68,249` lines (`ID_REGISTRO,PROBABILIDAD` header + `68,248` data rows), 100% row-by-row `ID_REGISTRO` match against `data/plantilla_envio.csv` and `data/prueba.csv` (`DL1000226` … `DL9999834`).
- **Probability Distribution**: `min = 0.01103`, `p01 = 0.03423`, `median = 0.18726`, `mean = 0.21925`, `p99 = 0.64336`, `max = 0.81753`, `std = 0.14312`, `68,248` unique finite probabilities in `[0, 1]`.
- **Row-Order Integrity (Spearman vs raw `prueba.csv` features)**: `NROENT_DIR_CONSUMO_RCC_3M` (`+0.7273`), `MTOUSO_TARJETA_RCC` (`+0.6503`), `NROENT_TOT_RCC` (`+0.6385`), `SOW_ENT` (`-0.5334`), `PROM_INC_RCC_ULT60M` (`-0.4318`); all component test arrays (`test_lgbm`, `test_catboost`, `test_xgb`) verified aligned (`Spearman >= 0.9946`).
- **Independent OOT August ROC-AUC (68,514 rows)**:
  - **Client-Disjoint OOT Aug**: `LGBM = 0.72657`, `XGB = 0.72523`, `CatBoost = 0.72490` → **Ensemble = `0.72668`**
  - **Standard OOT Aug**: **Ensemble = `0.73427`**
