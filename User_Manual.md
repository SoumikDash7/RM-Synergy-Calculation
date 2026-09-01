# User Manual — Media Mix & Synergy Analytics Platform

Welcome to the **Media Mix & Synergy Analytics Platform** user manual. This application automates linear modeling and Bayesian regression to evaluate marketing synergy effects across pairwise combinations of media channels.

---

## Table of Contents

1. [Application Overview](#1-application-overview)
2. [Step-by-Step Workflow](#2-step-by-step-workflow)
   - [Section 1 — Data Upload & Inspection](#section-1--data-upload--inspection)
   - [Section 2 — Variable Selection & Combinations](#section-2--variable-selection--combinations)
   - [Section 3 — Interaction ($A \times B$) Variable Generation](#section-3--interaction-a--b-variable-generation)
   - [Section 4 — Ordinary Least Squares (OLS) Analysis](#section-4--ordinary-least-squares-ols-analysis)
   - [Section 5 — Bayesian Regression Analysis](#section-5--bayesian-regression-analysis)
   - [Section 6 — Results & Export Deliverables](#section-6--results--export-deliverables)
3. [Prior Configuration Guide](#3-prior-configuration-guide)
4. [Performance & Parallel Processing Settings](#4-performance--parallel-processing-settings)
5. [Understanding Output Excel Files](#5-understanding-output-excel-files)
6. [Frequently Asked Questions (FAQ)](#6-frequently-asked-questions-faq)

---

## 1. Application Overview

The platform evaluates the combined impact of marketing channels $A$ and $B$ on a target performance KPI $Y$ (such as `Sales` or `Conversions`). 

For every unique pair of media channels selected, the model estimates:
$$\text{KPI} = \beta_0 + \beta_1 (\text{Channel}_A) + \beta_2 (\text{Channel}_B) + \beta_3 (\text{Channel}_A \times \text{Channel}_B) + \epsilon$$

Where:
- $\text{Channel}_A$ and $\text{Channel}_B$ are the base media inputs.
- $\text{Channel}_A \times \text{Channel}_B$ is the multiplicative interaction (synergy) term.
- $\beta_3$ measures the synergy response between Channel $A$ and Channel $B$.

---

## 2. Step-by-Step Workflow

### Section 1 — Data Upload & Inspection

1. Upload your dataset in **Excel (`.xlsx`, `.xls`)** or **CSV (`.csv`)** format.
2. If uploading a multi-sheet Excel file, select the desired worksheet from the dropdown menu.
3. Review the automatic data summary table (row counts, column names, missing value check).

*Example Synthetic Dataset Structure:*

| Week_ID | Sales_KPI | Media_Channel_A | Media_Channel_B | Media_Channel_C |
|:---:|:---:|:---:|:---:|:---:|
| 2026-W01 | 12,450 | 1,200 | 850 | 3,100 |
| 2026-W02 | 14,100 | 1,500 | 920 | 3,450 |

---

### Section 2 — Variable Configuration

1. **Dependent Variable ($Y$)**: Select your primary outcome metric (e.g., `Sales_KPI`).
2. **Vintage / Period Dimension Column**: Select the column that identifies your time/vintage dimension (e.g., `Week` or `Date`).
3. **Independent Variables ($X$)**: Select two or more media input variables (e.g., `Media_Channel_A`, `Media_Channel_B`, `Media_Channel_C`).
4. The system automatically computes the total number of pairwise combinations ($nC2$):
   $$\text{Total Pairs} = \frac{n(n - 1)}{2}$$

---

### Section 3 — Interaction ($A \times B$) Variable Generation

1. Click **Generate AXB Variables**.
2. The application computes the element-wise product for every unique pair:
   $$\text{Media\_Channel\_A\_Media\_Channel\_B} = \text{Media\_Channel\_A} \times \text{Media\_Channel\_B}$$
3. Download the processed dataset containing all $A \times B$ columns (`01_Data_With_AXB_Combinations.xlsx`).

---

### Section 4 — Ordinary Least Squares (OLS) Analysis

1. Click **Run OLS Analysis**.
2. The system fits an OLS regression model for every channel pair.
3. Models with singular matrices or zero-variance columns are safely flagged.
4. Download the OLS result workbooks:
   - `02_OLS_Separate_Sheets.xlsx` (Individual tabs per model)
   - `03_OLS_AXB_Summary.xlsx` (Summary table of all synergy coefficients)
   - `04_OLS_Beta_SE_For_Bayesian.xlsx` (OLS point estimates and standard errors)

---

### Section 5 — Bayesian Regression Analysis

In this stage, Markov Chain Monte Carlo (MCMC) sampling is performed via PyMC.

#### Sampling Settings
- **Quick Test Mode**: Check this box for fast sampling during initial testing (2 chains, 500 draws, 500 tune iterations). Checked by default. Uncheck for full production MCMC runs.
- **Chains**: Number of independent MCMC Markov chains (default: `4`).
- **Draws / Iterations**: Posterior samples per chain (default: `2000`).
- **Warmup / Tune**: Adaptation iterations (default: `2000`).
- **Target Acceptance**: Sampling step-size adaptation target (default: `0.95`).

---

### Section 6 — Results & Export Deliverables

Click **Run Bayesian Analysis**. Once sampling finishes, all final Excel reports are generated automatically for download in Section 6.

---

## 3. Prior Configuration Guide

The platform features a dual-panel prior configuration interface:

### A. Prior Variance Options
Controls how prior uncertainty ($\sigma^2$) is assigned to each variable:

1. **Custom Variance (Constant)** *(Default)*:
   - Applies a uniform prior variance (e.g. $V = 1000.0$) across all variables.
2. **OLS Standard Error**:
   - Automatically sets each variable's prior variance to its squared OLS standard error:
     $$\text{Prior Variance} = (\text{OLS Standard Error})^2 \implies \text{Prior SD} = \text{OLS SE}$$
   - Encodes a data-informed prior centered around OLS uncertainty.

### B. Prior Mean Options
Controls how prior means ($\mu$) are assigned to each variable:

1. **OLS Estimated Beta** *(Default)*:
   - Sets the prior mean for each variable to its corresponding OLS regression estimate.
2. **Custom Beta**:
   - Displays an editable table for base variables.
   - Enter explicit numerical prior means for specific base channels, while leaving un-edited variables on OLS beta defaults.
   - *Note: Interaction terms ($A \times B$) automatically retain OLS estimated betas.*

---

## 4. Performance & Parallel Processing Settings

To accelerate Bayesian model execution across many pairs, use the **Parallel Models (across pairs)** setting:

- **1 Model (Sequential)**: Models run one after another in a single process.
- **Parallel Execution ($N > 1$)**: Runs $N$ pair models concurrently in parallel background worker processes.

### Recommended Settings by PC Hardware

| Hardware Profile | Total CPU Cores | Recommended Parallel Setting |
|:---|:---:|:---:|
| **Standard Laptop / Quad-Core PC** | 4 Cores | **2** or **3** |
| **8-Core Workstation** | 8 Cores | **4** to **6** |
| **16-Core High-End Workstation** | 16 Cores | **8** to **12** |

> [!TIP]
> Setting parallel workers to **`Total CPU Cores - 1`** yields maximum speed while keeping 1 core free so your operating system and web browser stay smooth.

---

## 5. Understanding Output Excel Files

| File Name | Content Description |
|:---|:---|
| `01_Data_With_AXB_Combinations.xlsx` | Full raw dataset augmented with all calculated $A \times B$ interaction columns. |
| `02_OLS_Separate_Sheets.xlsx` | Detailed OLS regression stats split into separate Excel tabs per model pair. |
| `03_OLS_AXB_Summary.xlsx` | Consolidated summary table showing OLS coefficients, p-values, and $R^2$ for interaction terms. |
| `04_OLS_Beta_SE_For_Bayesian.xlsx` | Extracted OLS betas and standard errors passed as inputs into the Bayesian stage. |
| `05_Bayesian_Separate_Sheets.xlsx` | Detailed Bayesian posterior statistics (Estimate, Est.Error, 95% Credible Intervals) per model pair tab. |
| `06_Bayesian_AXB_Summary.xlsx` | Consolidated summary table of Bayesian posterior parameters for all pairs. |
| `07_Model_Run_Log.xlsx` | Execution log tracking success/failure status and error messages across all models. |
| `08_Run_Configuration.xlsx` | Metadata file archiving all selected hyperparameters, seed, and run settings for auditability. |
| `09_Synergy_Beta_Input.xlsx` | Staging input format containing Bayesian betas, full-column input sums, and the OLS interaction p-value (`Indep.P.Value of Var AxB`) for downstream attribution modeling. |

---

## 6. Frequently Asked Questions (FAQ)

#### Q: How are duplicate Excel sheet names handled when channel names are very long?
**A:** Excel restricts sheet names to 31 characters. The application automatically truncates sheet names to 31 characters and appends numeric suffixes (`~1`, `~2`) when long channel names collide, ensuring workbooks open cleanly without corruption.

#### Q: Why can't I edit custom prior means for interaction terms ($A \times B$)?
**A:** Interaction terms derive their prior mean directly from OLS estimates to maintain objective synergy estimation. Custom priors are restricted to base input variables.

#### Q: What happens if some records contain missing (`NaN`) values?
**A:** The application applies **Complete Case Analysis** on a per-model basis by automatically filtering out missing rows prior to fitting.
