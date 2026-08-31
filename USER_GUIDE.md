# 📊 Synergy & Media Mix Analytics Platform — User Guide

> **What this app does**: Automatically runs OLS and Bayesian regression on every pairwise combination of your media variables, generating synergy interaction terms (AXB = A × B) and exporting full statistical results to Excel.

---

## ⚡ Quick Start

### 1. Install dependencies (first time only)

```powershell
cd "d:\Soumik\Soumik\Starcom\Spotfiy V2 (Mind Measure)\Synergy codes"
pip install -r requirements.txt
```

### 2. Launch the app

```powershell
streamlit run app.py
```

The app will open automatically in your browser at `http://localhost:8501`.

---

## 🗂️ Input Data Requirements

| Requirement | Details |
|-------------|---------|
| **Supported formats** | `.xlsx`, `.xls`, `.csv` |
| **Dependent variable** | Must be a numeric column (e.g. `Awareness`, `Sales`) |
| **Independent variables** | Any numeric columns (at least 2 required) |
| **Non-model columns** | Date/index columns like `Week`, `Year`, `ID` — these will be excluded |
| **Missing values** | Handled automatically (complete-case per model, no imputation) |



---

## 🔢 Step-by-Step Walkthrough

### STEP 1 — Upload Your Data

1. Click **"Browse files"** or drag and drop your Excel/CSV file
2. If it's an Excel file, **select the sheet** from the dropdown
3. The app will display:
   - Row count and column count
   - A preview of the first 5 rows
   - Detected data types for every column

---

### STEP 2 — Select the Dependent Variable

- Use the **"Select Dependent Variable (Y)"** dropdown
- Choose the variable you want to model
- The app validates this immediately — if it's missing or non-numeric, you'll see a clear error

---

### STEP 3 — Review & Configure Variables

**Exclude non-model columns:**
- The app auto-detects common index columns (`Week`, `Year`, `ID`, `Date`)
- Use the multiselect box to exclude any other columns you don't want in the models
- The remaining numeric columns become your **independent variables**


### STEP 4 — Generate AXB Interaction Variables

Click **"Generate AXB Variables"**

The app creates every interaction term automatically:

```
AXB = A × B (literal multiplication)

After generation:
- A **preview** of the AXB columns is shown
- You can **download** `01_Data_With_AXB_Combinations.xlsx`

---

### STEP 5 — Run OLS Analysis

Click **"Run OLS Analysis"**

For every pair (A, B), the app fits:

```
Y ~ A + B + AXB   (with constant intercept)
```

A progress bar shows: `OLS model 76 / 91

Each model extracts:
- Intercept coefficient & p-value
- Beta, SE, t-value, p-value for A, B, and AXB
- R², Adjusted R², and N (observations used)

**3 Excel files are generated:**

| File | Contents |
|------|----------|
| `02_OLS_Separate_Sheets.xlsx` | One sheet per model, 3-row table |
| `03_OLS_AXB_Summary.xlsx` | One row per model (summary) |
| `04_OLS_Beta_SE_For_Bayesian.xlsx` | Beta & SE (3 rows per model = 273 total) |

---

### STEP 6 — Configure & Run Bayesian Analysis

#### Bayesian Settings

| Setting | Default | Description |
|---------|---------|-------------|
| **Intercept Prior Mean** | `0` | Prior mean for the intercept |
| **Intercept Prior Variance** | `1,000,000` | Large = weakly informative intercept prior |
| **A/B/AXB Prior Variance (V)** | `1,000` | Controls how tightly OLS betas anchor the prior |
| **Sigma Prior Scale** | `1,000` | Scale of the HalfNormal prior on residual SD |
| **Chains** | `2` (Quick) / `4` (Full) | Number of MCMC chains |
| **Draws / Iterations** | `500` (Quick) / `2000+` (Full) | Posterior samples per chain |
| **Warmup / Tune** | `500` (Quick) / `2000+` (Full) | Burn-in samples (discarded) |
| **Target Acceptance** | `0.95` | adapt_delta equivalent — higher = more careful steps |
| **Random Seed** | `1234` | For reproducibility |
| **CPU Cores** | `1` | Keep at 1 on Windows to avoid spawn issues |

#### How priors are set

The OLS coefficients **automatically become Bayesian prior means** — no manual entry needed:

```
βA ~ Normal(OLS_βA,   √V)
βB ~ Normal(OLS_βB,   √V)
βAXB ~ Normal(OLS_βAXB, √V)
Intercept ~ Normal(intercept_mean, √intercept_variance)
σ ~ HalfNormal(sigma_prior_scale)
```

#### Quick Test vs Full Run

| Mode | Chains | Draws | Warmup | Use When |
|------|--------|-------|--------|----------|
| ⚡ Quick Test | 2 | 500 | 500 | First run, checking results |
| 🔬 Full Run | 4 | 2000+ | 2000+ | Final production output |

Click **"Run Bayesian Analysis"**

A progress bar shows: `Bayesian model 38 / 91`

**2 Excel files are generated:**

| File | Contents |
|------|----------|
| `05_Bayesian_Separate_Sheets.xlsx` | One sheet per model with Parameter / Estimate / Est.Error / Q2.5 / Q97.5 |
| `06_Bayesian_AXB_Summary.xlsx` | One row per model with all A, B, AB posterior summaries + credible intervals |

---

### STEP 7 — Download All Results

After both stages complete, the **Run Summary Dashboard** shows:

```
Dependent Variable:          Awareness
Independent Variables:       14
AXB Variables Generated:     91
Successful OLS Models:       91
Failed OLS Models:           0
Successful Bayesian Models:  91
Failed Bayesian Models:      0
Random Seed Used:            1234
```

All 8 output files are available for download:

| # | File | Contents |
|---|------|----------|
| 01 | `01_Data_With_AXB_Combinations.xlsx` | Full processed dataset |
| 02 | `02_OLS_Separate_Sheets.xlsx` | Per-model OLS tables |
| 03 | `03_OLS_AXB_Summary.xlsx` | OLS summary (1 row/model) |
| 04 | `04_OLS_Beta_SE_For_Bayesian.xlsx` | OLS beta/SE audit file |
| 05 | `05_Bayesian_Separate_Sheets.xlsx` | Per-model Bayesian posteriors |
| 06 | `06_Bayesian_AXB_Summary.xlsx` | Bayesian summary (1 row/model) |
| 07 | `07_Model_Run_Log.xlsx` | Success/failure log for every model |
| 08 | `08_Run_Configuration.xlsx` | All settings used for this run |

---

## ⚠️ Common Issues & Fixes

| Issue | Cause | Fix |
|-------|-------|-----|
| `ERROR: Dependent variable 'X' not found` | Column name mismatch | Check spelling in the dropdown — column names are case-sensitive |
| `At least 2 independent variables required` | Too many columns excluded | Deselect some columns in the "Exclude" box |
| `Zero variance detected in: X` | Column has the same value for all rows | Exclude that column — it cannot be modelled |
| Bayesian sampling is very slow | Too many chains/draws | Enable **Quick Test Mode** (2 chains, 500 draws) |
| PyMC error on Windows | Multi-core spawning issue | Keep **CPU Cores = 1** |
| App reruns/resets mid-analysis | Streamlit reactive model | Do not change any widget while a run is in progress |

---

## 📁 Output Files Location

All files are saved to:
```
Synergy codes/outputs/
```

They are also available as **download buttons** directly inside the app.

