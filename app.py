import streamlit as st
import os
import pandas as pd
import numpy as np
import tempfile

# Import pipeline modules
from src.data_processing import load_data, detect_numeric_variables, get_sheet_names
from src.combination_generator import generate_combinations, calculate_expected_combinations, create_axb_variables
from src.validation import validate_dependent_variable, validate_independent_variables, detect_zero_variance_variables
from src.ols_analysis import run_all_ols_models
from src.bayesian_analysis import run_all_bayesian_models
from src.prior_builder import PriorConfig, CustomPriorSpec, validate_custom_priors
from src.excel_export import (
    export_data_with_axb,
    export_ols_separate_sheets,
    export_ols_axb_summary,
    export_ols_beta_se_for_bayesian,
    export_bayesian_separate_sheets,
    export_bayesian_axb_summary,
    export_model_run_log,
    export_run_configuration,
    export_synergy_beta_input
)

# Streamlit Cached Wrappers for Data I/O & Heavy Transformations
@st.cache_data(show_spinner=False)
def _cached_load_data(file_path, sheet_name, file_mtime):
    return load_data(file_path, sheet_name=sheet_name)

@st.cache_data(show_spinner=False)
def _cached_create_axb_variables(df, pairs):
    return create_axb_variables(df, pairs)

# Page Configuration
st.set_page_config(
    page_title="Synergy & Media Mix Analytics Platform",
    page_icon="📊",
    layout="wide"
)

# Custom Premium Styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');
    
    /* Global font override */
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Gradient Banner */
    .title-banner {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        padding: 2.5rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin-bottom: 2.5rem;
        box-shadow: 0 4px 15px rgba(0,0,0,0.15);
    }
    
    .title-banner h1 {
        font-size: 2.8rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.5px;
        color: #ffffff !important;
    }
    
    .title-banner p {
        font-size: 1.15rem;
        opacity: 0.9;
        margin-top: 0.5rem;
        font-weight: 300;
    }
    
    /* Custom section styling */
    .section-header {
        font-size: 1.4rem;
        font-weight: 600;
        color: #1e3c72;
        border-bottom: 2px solid #e0e0e0;
        padding-bottom: 0.4rem;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    
    /* Styled container cards */
    .status-card {
        background-color: #f8f9fa;
        border-left: 5px solid #2a5298;
        padding: 1.2rem;
        border-radius: 4px;
        margin-bottom: 1.2rem;
    }
</style>
""", unsafe_allow_html=True)

# Application Header
st.markdown("""
<div class="title-banner">
    <h1>Synergy & Media Mix Analytics Platform</h1>
    <p>Automated Ordinary Least Squares & Bayesian Interaction Modeling</p>
</div>
""", unsafe_allow_html=True)

# Initialize Session State
if 'raw_df' not in st.session_state:
    st.session_state.raw_df = None
if 'processed_df' not in st.session_state:
    st.session_state.processed_df = None
if 'file_name' not in st.session_state:
    st.session_state.file_name = None
if 'sheet_name' not in st.session_state:
    st.session_state.sheet_name = None
if 'file_path' not in st.session_state:
    st.session_state.file_path = None
if 'dep_var' not in st.session_state:
    st.session_state.dep_var = None
if 'ind_vars' not in st.session_state:
    st.session_state.ind_vars = []
if 'pairs' not in st.session_state:
    st.session_state.pairs = []
if 'axb_cols' not in st.session_state:
    st.session_state.axb_cols = []
if 'ols_results' not in st.session_state:
    st.session_state.ols_results = None
if 'bayesian_results' not in st.session_state:
    st.session_state.bayesian_results = None
if 'step3_done' not in st.session_state:
    st.session_state.step3_done = False
if 'step4_done' not in st.session_state:
    st.session_state.step4_done = False
if 'step5_done' not in st.session_state:
    st.session_state.step5_done = False
if 'vintage_col' not in st.session_state:
    st.session_state.vintage_col = None
if 'step6_done' not in st.session_state:
    st.session_state.step6_done = False
if 'synergy_failed_models' not in st.session_state:
    st.session_state.synergy_failed_models = []

# Sidebar Info
st.sidebar.title("Configuration Summary")
if st.session_state.raw_df is not None:
    st.sidebar.markdown(f"**Dataset**: `{st.session_state.file_name}`")
    if st.session_state.sheet_name:
        st.sidebar.markdown(f"**Sheet**: `{st.session_state.sheet_name}`")
    st.sidebar.markdown(f"**Observations**: `{len(st.session_state.raw_df)}`")
    st.sidebar.markdown(f"**Total Columns**: `{len(st.session_state.raw_df.columns)}`")
    
if st.session_state.dep_var:
    st.sidebar.markdown(f"**Dependent Variable**: `{st.session_state.dep_var}`")
    
if st.session_state.ind_vars:
    st.sidebar.markdown(f"**Independent Variables**: `{len(st.session_state.ind_vars)}` selected")
    st.sidebar.markdown(f"**Expected Combinations**: `{len(st.session_state.pairs)}`")

# SECTION 1 — DATA INPUT
st.markdown('<div class="section-header">SECTION 1 — DATA INPUT</div>', unsafe_allow_html=True)

uploaded_file = st.file_uploader("Upload your Excel or CSV dataset (.xlsx, .xls, .csv)", type=["xlsx", "xls", "csv"])

if uploaded_file is not None:
    # Save locally to ensure we have a file path
    temp_dir = "temp"
    if not os.path.exists(temp_dir):
        os.makedirs(temp_dir)
    file_path = os.path.join(temp_dir, uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
        
    st.session_state.file_path = file_path
    st.session_state.file_name = uploaded_file.name
    
    # Check for sheets if Excel
    sheets = get_sheet_names(file_path)
    selected_sheet = None
    if sheets:
        selected_sheet = st.selectbox("Select Excel Sheet", sheets)
        st.session_state.sheet_name = selected_sheet
    else:
        st.session_state.sheet_name = None
        
    # Load the data
    try:
        file_mtime = os.path.getmtime(file_path) if os.path.exists(file_path) else 0
        df = _cached_load_data(file_path, st.session_state.sheet_name, file_mtime)
        st.session_state.raw_df = df
        
        # Display Info
        st.success(f"Successfully loaded dataset '{uploaded_file.name}'")
        col1, col2, col3 = st.columns(3)
        col1.metric("Row Count (Observations)", df.shape[0])
        col2.metric("Column Count", df.shape[1])
        
        st.markdown("**Data Preview (First 5 Rows):**")
        st.dataframe(df.head(5))
        
        # Display column data types in expander
        with st.expander("Show Column Data Types"):
            dtypes_df = pd.DataFrame({
                "Column Name": df.columns,
                "Detected Type": [str(t) for t in df.dtypes]
            })
            st.dataframe(dtypes_df)
            
    except Exception as e:
        st.error(f"Error loading dataset: {str(e)}")

# Enforce file upload before moving further
if st.session_state.raw_df is not None:
    df = st.session_state.raw_df
    
    # SECTION 2 — VARIABLE CONFIGURATION
    st.markdown('<div class="section-header">SECTION 2 — VARIABLE CONFIGURATION</div>', unsafe_allow_html=True)
    
    # Select dependent variable
    all_columns = list(df.columns)
    dep_var_index = 0
    if "Awareness" in all_columns:
        dep_var_index = all_columns.index("Awareness")
        
    dep_var = st.selectbox("Select Dependent Variable (Y)", all_columns, index=dep_var_index)
    
    # Validate dependent variable
    try:
        validate_dependent_variable(df, dep_var)
        st.session_state.dep_var = dep_var
        st.info(f"Dependent variable validation passed: `{dep_var}` is ready for analysis.")
    except ValueError as val_err:
        st.error(str(val_err))
        st.stop()  # STOP pipeline execution
        
    # Detect numerical columns (excluding dependent variable)
    numeric_cols = detect_numeric_variables(df)
    candidate_ind_vars = [c for c in numeric_cols if c != dep_var]
    
    # Allow user to exclude columns
    # Provide defaults to exclude like Week, Year, ID
    default_excludes = [c for c in df.columns if c.lower() in ['week', 'year', 'id', 'date']]
    
    st.markdown("**Exclude Non-Model Columns:**")
    excluded_cols = st.multiselect(
        "Select columns to exclude from combinations (e.g. ID, date indices, controls):",
        all_columns,
        default=default_excludes
    )
    
    # Final active independent variables
    active_ind_vars = [c for c in candidate_ind_vars if c not in excluded_cols]
    st.session_state.ind_vars = active_ind_vars
    
    # Display independent variable count
    st.markdown(f"**Number of active independent variables selected**: `{len(active_ind_vars)}`")
    with st.expander("View selected independent variables"):
        st.write(active_ind_vars)
        
    # SECTION 3 — COMBINATION GENERATION
    st.markdown('<div class="section-header">SECTION 3 — COMBINATION GENERATION</div>', unsafe_allow_html=True)
    
    n_vars = len(active_ind_vars)
    expected_combos = calculate_expected_combinations(n_vars)
    st.session_state.pairs = generate_combinations(active_ind_vars)
    
    col1, col2 = st.columns(2)
    col1.metric("Independent Variables (n)", n_vars)
    col2.metric("Expected Combinations (nC2)", expected_combos)
    
    # Validation checks before combination generation
    validation_passed = True
    try:
        validate_independent_variables(df, active_ind_vars, dep_var)
    except ValueError as val_err:
        st.error(str(val_err))
        validation_passed = False
        
    # Zero variance check
    zero_var_cols = detect_zero_variance_variables(df, active_ind_vars)
    if zero_var_cols:
        st.warning(f"⚠️ Zero variance (constant values) detected in the following variables: {', '.join(zero_var_cols)}. These columns will cause model collinearity issues.")
        
    if validation_passed:
        if st.button("Generate AXB Variables"):
            with st.spinner("Generating interaction terms..."):
                processed_df, axb_cols = _cached_create_axb_variables(df, st.session_state.pairs)
                st.session_state.processed_df = processed_df
                st.session_state.axb_cols = axb_cols
                st.session_state.step3_done = True
                st.success(f"Generated {len(axb_cols)} interaction columns successfully!")
                
        if st.session_state.step3_done and st.session_state.processed_df is not None:
            # Export and provide download link
            file_01 = export_data_with_axb(st.session_state.processed_df)
            
            st.markdown("**Interaction Columns Preview:**")
            st.dataframe(st.session_state.processed_df[st.session_state.axb_cols].head(5))
            
            with open(file_01, "rb") as f:
                st.download_button(
                    label="📥 Download processed dataset with AXB columns (01_Data_With_AXB_Combinations.xlsx)",
                    data=f,
                    file_name="01_Data_With_AXB_Combinations.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                )
                
    # SECTION 4 — OLS ANALYSIS
    st.markdown('<div class="section-header">SECTION 4 — OLS ANALYSIS</div>', unsafe_allow_html=True)
    
    if not st.session_state.step3_done:
        st.info("Complete AXB variable generation first.")
    else:
        st.markdown(f"Ready to fit `{expected_combos}` OLS models.")
        
        if st.button("Run OLS Analysis"):
            ols_progress_bar = st.progress(0)
            ols_status_text = st.empty()
            
            def update_ols_progress(curr, total, model_name):
                ols_progress_bar.progress(curr / total)
                ols_status_text.text(f"Currently running: OLS model {curr} / {total} — {model_name}")
                
            with st.spinner("Fitting OLS models..."):
                ols_results = run_all_ols_models(
                    st.session_state.processed_df, 
                    st.session_state.dep_var, 
                    st.session_state.pairs,
                    progress_callback=update_ols_progress
                )
                
            st.session_state.ols_results = ols_results
            st.session_state.step4_done = True
            st.success("OLS Analysis Stage Complete!")
            
        if st.session_state.step4_done and st.session_state.ols_results is not None:
            # Compute stats
            n_success = sum(1 for r in st.session_state.ols_results.values() if r["status"] == "SUCCESS")
            n_failed = len(st.session_state.ols_results) - n_success
            
            st.markdown(f"**OLS Run Results**: Successes: `{n_success}` | Failures: `{n_failed}`")
            
            # Export files
            file_02 = export_ols_separate_sheets(st.session_state.ols_results, st.session_state.pairs)
            file_03 = export_ols_axb_summary(st.session_state.ols_results, st.session_state.pairs)
            file_04 = export_ols_beta_se_for_bayesian(st.session_state.ols_results, st.session_state.pairs)
            
            # Download buttons
            col1, col2, col3 = st.columns(3)
            with open(file_02, "rb") as f:
                col1.download_button("📥 Separate Model Sheets (02_OLS_Separate_Sheets.xlsx)", f, "02_OLS_Separate_Sheets.xlsx")
            with open(file_03, "rb") as f:
                col2.download_button("📥 Summary of Models (03_OLS_AXB_Summary.xlsx)", f, "03_OLS_AXB_Summary.xlsx")
            with open(file_04, "rb") as f:
                col3.download_button("📥 Beta / SE for Bayesian (04_OLS_Beta_SE_For_Bayesian.xlsx)", f, "04_OLS_Beta_SE_For_Bayesian.xlsx")
                
    # SECTION 5 — BAYESIAN ANALYSIS
    st.markdown('<div class="section-header">SECTION 5 — BAYESIAN ANALYSIS</div>', unsafe_allow_html=True)
    
    if not st.session_state.step4_done:
        st.info("Complete OLS Analysis stage first.")
    else:
        st.markdown("### Bayesian Settings & Hyperparameters")
        
        # Test Mode options
        quick_test = st.checkbox("Quick Test Mode (Faster sampling settings)", value=True)
        
        col1, col2 = st.columns(2)
        intercept_mean = col1.number_input("Intercept Prior Mean", value=0.0)
        intercept_variance = col2.number_input("Intercept Prior Variance", value=1000000.0, format="%f")
        
        col4, col5 = st.columns(2)
        sigma_prior_scale = col4.number_input("Sigma Prior Scale", value=1000.0)
        random_seed = col5.number_input("Random Seed", value=1234, step=1)
        
        # Sampling settings
        if quick_test:
            chains = 2
            draws = 500
            tune = 500
            st.info("⚡ Quick Test Mode active: Chains=2, Draws=500, Warmup/Tune=500")
        else:
            col6, col7, col8 = st.columns(3)
            chains = col6.number_input("Chains", min_value=1, max_value=8, value=4)
            draws = col7.number_input("Draws / Iterations", min_value=100, value=2000, step=100)
            tune = col8.number_input("Warmup / Tune", min_value=100, value=2000, step=100)
            
        col_c1, col_c2 = st.columns(2)
        target_accept = col_c1.slider("Target Acceptance / adapt_delta equivalent", min_value=0.80, max_value=0.99, value=0.95, step=0.01)
        n_workers = col_c2.number_input("Parallel Models (across pairs)", min_value=1, max_value=os.cpu_count() or 4, value=1, step=1, help="Number of models to run concurrently in parallel worker processes.")
        cores = col_c1.number_input("Parallel CPU Cores (within model — Recommended: 1)", min_value=1, value=1, step=1)

        # ── PRIOR CONFIGURATION ──────────────────────────────────────────────
        st.markdown("#### Prior Configuration")
        st.markdown("Configure how prior **variance** and prior **mean** are set for each variable.")

        pc_col1, pc_col2 = st.columns(2, gap="large")

        # ── Variance ─────────────────────────────────────────────────────────
        with pc_col1:
            st.markdown("**Prior Variance**")
            prior_mode = st.radio(
                "Variance option:",
                options=["constant", "ols_se"],
                format_func=lambda m: {
                    "constant": "Custom Variance — single value for all variables",
                    "ols_se":   "OLS Standard Error — use OLS SE per variable",
                }[m],
                index=0,
                key="prior_variance_mode",
                help=(
                    "Custom Variance: enter one number applied to every variable. "
                    "OLS SE: each variable's prior variance = (OLS standard error)², "
                    "so prior SD = OLS SE."
                )
            )
            if prior_mode == "constant":
                prior_variance = st.number_input(
                    "Prior Variance (V)",
                    value=1000.0, min_value=0.001, format="%f",
                    key="constant_prior_variance",
                    help="Applied uniformly to all A, B, and AXB coefficients."
                )
            else:
                prior_variance = 1000.0   # kept for backward-compat; not used by prior_builder
                st.caption(
                    "Prior variance = (OLS SE)² per variable. "
                    "Prior SD = OLS SE — no additional input required."
                )

        # ── Mean ─────────────────────────────────────────────────────────────
        with pc_col2:
            st.markdown("**Prior Mean**")
            mean_mode = st.radio(
                "Mean option:",
                options=["ols_beta", "custom_beta"],
                format_func=lambda m: {
                    "ols_beta":    "OLS Estimated Beta — use OLS coefficient as prior mean",
                    "custom_beta": "Custom Beta — enter a custom mean per variable",
                }[m],
                index=0,
                key="prior_mean_mode",
                help=(
                    "OLS Estimated Beta: the Bayesian prior mean for each coefficient is "
                    "set to its OLS estimate (standard approach). "
                    "Custom Beta: override the prior mean for any base variable."
                )
            )

        # ── Custom Beta table (shown only when custom_beta is selected) ───────
        custom_priors_dict = {}
        custom_prior_valid = True

        if mean_mode == "custom_beta":
            st.markdown("##### Custom Prior Means — base variables only")
            st.caption(
                "Enter a prior mean for each variable you want to override. "
                "Leave blank to fall back to the OLS estimated beta for that variable. "
                "Interaction variables (e.g. Var_A_Var_B) always use OLS beta and cannot be overridden here."
            )

            mean_rows = [
                {"Variable": var, "Custom Prior Mean": None}
                for var in st.session_state.ind_vars
            ]

            edited_means_df = st.data_editor(
                pd.DataFrame(mean_rows),
                column_config={
                    "Variable": st.column_config.TextColumn("Variable", disabled=True),
                    "Custom Prior Mean": st.column_config.NumberColumn(
                        "Custom Prior Mean",
                        help="Leave blank to use the OLS estimated beta for this variable.",
                        required=False,
                    ),
                },
                hide_index=True,
                use_container_width=True,
                key="custom_means_editor"
            )

            # Parse filled-in rows into CustomPriorSpec dict (mean only; variance from auto mode)
            for _, row in edited_means_df.iterrows():
                mean_val = row["Custom Prior Mean"]
                has_mean = mean_val is not None and not (isinstance(mean_val, float) and np.isnan(mean_val))
                if has_mean:
                    custom_priors_dict[row["Variable"]] = CustomPriorSpec(
                        mean=float(mean_val),
                        variance=None,   # variance always from auto mode (constant or ols_se)
                    )

            # Live validation feedback
            if custom_priors_dict:
                try:
                    validate_custom_priors(custom_priors_dict, st.session_state.ind_vars)
                    st.success(
                        f"✅ Custom prior means set for: {list(custom_priors_dict.keys())}. "
                        f"All other variables will use OLS estimated beta."
                    )
                except ValueError as ve:
                    st.error(str(ve))
                    custom_prior_valid = False
            else:
                st.info("No custom means entered — all variables will use OLS estimated beta.")

        # Build PriorConfig (assembled before the Run button)
        prior_config = PriorConfig(
            mode=prior_mode,
            constant_variance_value=float(prior_variance),
            custom_priors=custom_priors_dict if custom_prior_valid else {},
        )

        # Assemble sampling settings (prior_variance kept for backward-compat fallback)
        bayesian_settings = {
            "intercept_mean": intercept_mean,
            "intercept_variance": intercept_variance,
            "prior_variance": prior_variance,
            "sigma_prior_scale": sigma_prior_scale,
            "chains": chains,
            "draws": draws,
            "tune": tune,
            "target_accept": target_accept,
            "seed": int(random_seed),
            "cores": int(cores)
        }
        
        # Display model count
        n_ols_success = sum(1 for r in st.session_state.ols_results.values() if r["status"] == "SUCCESS")
        st.markdown(f"Ready to fit `{n_ols_success}` Bayesian models (from successful OLS models).")
        
        if st.button("Run Bayesian Analysis"):
            bay_progress_bar = st.progress(0)
            bay_status_text = st.empty()
            
            def update_bay_progress(curr, total, model_name):
                bay_progress_bar.progress(curr / total)
                bay_status_text.text(f"Currently running: Bayesian model {curr} / {total} — {model_name}")
                
            with st.spinner("Fitting Bayesian models (this may take some time depending on Draws/Chains)..."):
                bayesian_results = run_all_bayesian_models(
                    st.session_state.processed_df,
                    st.session_state.dep_var,
                    st.session_state.pairs,
                    st.session_state.ols_results,
                    bayesian_settings,
                    prior_config=prior_config,
                    base_variables=st.session_state.ind_vars,
                    n_workers=int(n_workers),
                    progress_callback=update_bay_progress
                )
                
            st.session_state.bayesian_results = bayesian_results
            st.session_state.step5_done = True
            st.success("Bayesian Analysis Stage Complete!")
            
        if st.session_state.step5_done and st.session_state.bayesian_results is not None:
            n_bay_success = sum(1 for r in st.session_state.bayesian_results.values() if r["status"] == "SUCCESS")
            n_bay_failed = len(st.session_state.bayesian_results) - n_bay_success
            
            st.markdown(f"**Bayesian Run Results**: Successes: `{n_bay_success}` | Failures: `{n_bay_failed}`")
            
            # Export Bayesian files
            file_05 = export_bayesian_separate_sheets(st.session_state.bayesian_results, st.session_state.pairs)
            file_06 = export_bayesian_axb_summary(st.session_state.bayesian_results, st.session_state.pairs)
            
            # Download buttons
            col1, col2 = st.columns(2)
            with open(file_05, "rb") as f:
                col1.download_button("📥 Separate Bayesian Sheets (05_Bayesian_Separate_Sheets.xlsx)", f, "05_Bayesian_Separate_Sheets.xlsx")
            with open(file_06, "rb") as f:
                col2.download_button("📥 Summary of Bayesian Models (06_Bayesian_AXB_Summary.xlsx)", f, "06_Bayesian_AXB_Summary.xlsx")

            # ── SYNERGY BETA INPUT ──────────────────────────────────────────────
            st.markdown("""
<div class="section-header" style="margin-top:2rem;">SYNERGY BETA INPUT — Generate Staging Table</div>
""", unsafe_allow_html=True)

            st.markdown(
                "Select the column in your dataset that identifies the **vintage** dimension. "
                "The application uses this to validate your data — input values are aggregated "
                "across **all rows** (full vintage period)."
            )

            # Vintage column selector — user must explicitly choose; no column name assumed
            all_proc_cols = list(st.session_state.processed_df.columns)

            # Sensible default: pre-select if a 'vintage'-like column exists
            default_vintage_idx = 0
            for _i, _c in enumerate(all_proc_cols):
                if _c.lower() in ["vintage", "vintage_period", "period", "wave"]:
                    default_vintage_idx = _i
                    break

            selected_vintage_col = st.selectbox(
                "Vintage Column",
                options=all_proc_cols,
                index=default_vintage_idx,
                key="vintage_col_selector",
                help="Select the column that identifies vintages/periods. Required for validation."
            )

            if st.button("Generate Synergy Beta Input File (09_Synergy_Beta_Input.xlsx)"):
                # Validate vintage column exists in processed_df
                if selected_vintage_col not in st.session_state.processed_df.columns:
                    st.error(
                        f"❌ ERROR: Vintage column '{selected_vintage_col}' does not exist in the "
                        f"processed dataframe. Please select a valid column."
                    )
                else:
                    with st.spinner("Building Synergy Beta Input table..."):
                        try:
                            file_09, synergy_failed = export_synergy_beta_input(
                                bayesian_results=st.session_state.bayesian_results,
                                pairs=st.session_state.pairs,
                                processed_df=st.session_state.processed_df,
                                vintage_col=selected_vintage_col,
                                ols_results=st.session_state.ols_results,
                            )
                            st.session_state.vintage_col = selected_vintage_col
                            st.session_state.synergy_failed_models = synergy_failed
                            st.session_state.step6_done = True
                            st.success(f"✅ Synergy Beta Input file generated successfully!")
                        except ValueError as ve:
                            st.error(f"❌ Configuration error: {ve}")
                        except Exception as ex:
                            st.error(f"❌ Unexpected error generating Synergy file: {ex}")

            if st.session_state.step6_done:
                # Show failed model warnings if any
                if st.session_state.synergy_failed_models:
                    with st.expander(
                        f"⚠️ {len(st.session_state.synergy_failed_models)} model(s) skipped due to missing Bayesian parameters",
                        expanded=False
                    ):
                        for fail_msg in st.session_state.synergy_failed_models:
                            st.warning(fail_msg)

                synergy_path = os.path.join("outputs", "09_Synergy_Beta_Input.xlsx")
                if os.path.exists(synergy_path):
                    with open(synergy_path, "rb") as f:
                        st.download_button(
                            label="📥 Download Synergy Beta Input (09_Synergy_Beta_Input.xlsx)",
                            data=f,
                            file_name="09_Synergy_Beta_Input.xlsx",
                            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                        )
                    st.info(
                        f"Vintage column used for validation: `{st.session_state.vintage_col}` | "
                        f"Rows in Synergy file: "
                        f"`{sum(1 for r in st.session_state.bayesian_results.values() if r.get('status') == 'SUCCESS') - len(st.session_state.synergy_failed_models)}`"
                    )
                
    # SECTION 6 — DOWNLOAD RESULTS & DASHBOARD
    st.markdown('<div class="section-header">SECTION 6 — DOWNLOAD RESULTS</div>', unsafe_allow_html=True)
    
    if not st.session_state.step5_done:
        st.info("Complete OLS and Bayesian runs to generate the final download folder and configuration log.")
    else:
        # Create Run Log and Run Configuration
        file_07 = export_model_run_log(st.session_state.ols_results, st.session_state.bayesian_results, st.session_state.pairs)
        
        config_dict = {
            "Input file": st.session_state.file_name,
            "Input sheet": st.session_state.sheet_name or "N/A (CSV)",
            "Dependent variable": st.session_state.dep_var,
            "Independent variables": st.session_state.ind_vars,
            "Number of variables": len(st.session_state.ind_vars),
            "Number of combinations": len(st.session_state.pairs),
            "Prior variance mode": prior_mode,
            "Constant variance value (V)": bayesian_settings["prior_variance"] if prior_mode == "constant" else "N/A (OLS-SE mode)",
            "Custom priors": (
                str({k: {"mean": v.mean, "variance": v.variance} for k, v in prior_config.custom_priors.items()})
                if prior_config.custom_priors else "None"
            ),
            "Intercept mean": bayesian_settings["intercept_mean"],
            "Intercept variance": bayesian_settings["intercept_variance"],
            "Sigma prior scale": bayesian_settings["sigma_prior_scale"],
            "Chains": bayesian_settings["chains"],
            "Iterations (draws)": bayesian_settings["draws"],
            "Warmup (tune)": bayesian_settings["tune"],
            "Target acceptance": bayesian_settings["target_accept"],
            "Seed": bayesian_settings["seed"]
        }
        file_08 = export_run_configuration(config_dict)
        
        # Display dashboard statistics
        ols_success = sum(1 for r in st.session_state.ols_results.values() if r["status"] == "SUCCESS")
        ols_failed = len(st.session_state.ols_results) - ols_success
        bay_success = sum(1 for r in st.session_state.bayesian_results.values() if r["status"] == "SUCCESS")
        bay_failed = len(st.session_state.bayesian_results) - bay_success
        
        st.markdown("### Run Summary Dashboard")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Dependent Variable", st.session_state.dep_var)
        col2.metric("Independent Variables", len(st.session_state.ind_vars))
        col3.metric("AXB Generated Columns", len(st.session_state.axb_cols))
        col4.metric("Expected Models", len(st.session_state.pairs))
        
        col5, col6, col7, col8 = st.columns(4)
        col5.metric("Successful OLS Models", ols_success)
        col6.metric("Failed OLS Models", ols_failed)
        col7.metric("Successful Bayesian Models", bay_success)
        col8.metric("Failed Bayesian Models", bay_failed)
        
        st.markdown(f"**Random Seed Used**: `{bayesian_settings['seed']}`")
        
        st.markdown("### All Output Files for Download")
        
        dl_col1, dl_col2 = st.columns(2)
        
        with dl_col1:
            st.markdown("**Data & Log Files**")
            file_list_data = [
                ("01_Data_With_AXB_Combinations.xlsx", "01_Data_With_AXB_Combinations.xlsx"),
                ("07_Model_Run_Log.xlsx", "07_Model_Run_Log.xlsx"),
                ("08_Run_Configuration.xlsx", "08_Run_Configuration.xlsx")
            ]
            for file_name, file_label in file_list_data:
                path = os.path.join("outputs", file_name)
                if os.path.exists(path):
                    with open(path, "rb") as f:
                        st.download_button(f"📥 Download {file_label}", f, file_name)
                        
        with dl_col2:
            st.markdown("**Model Output Files**")
            file_list_models = [
                ("02_OLS_Separate_Sheets.xlsx", "02_OLS_Separate_Sheets.xlsx"),
                ("03_OLS_AXB_Summary.xlsx", "03_OLS_AXB_Summary.xlsx"),
                ("04_OLS_Beta_SE_For_Bayesian.xlsx", "04_OLS_Beta_SE_For_Bayesian.xlsx"),
                ("05_Bayesian_Separate_Sheets.xlsx", "05_Bayesian_Separate_Sheets.xlsx"),
                ("06_Bayesian_AXB_Summary.xlsx", "06_Bayesian_AXB_Summary.xlsx"),
                ("09_Synergy_Beta_Input.xlsx", "09_Synergy_Beta_Input.xlsx")
            ]
            for file_name, file_label in file_list_models:
                path = os.path.join("outputs", file_name)
                if os.path.exists(path):
                    with open(path, "rb") as f:
                        st.download_button(f"📥 Download {file_label}", f, file_name)
