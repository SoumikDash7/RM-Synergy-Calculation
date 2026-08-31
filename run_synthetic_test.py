import os
import pandas as pd
import numpy as np
from src.utils import generate_synthetic_dataset
from src.combination_generator import generate_combinations, create_axb_variables
from src.validation import validate_dependent_variable, validate_independent_variables
from src.ols_analysis import run_all_ols_models
from src.bayesian_analysis import run_all_bayesian_models
from src.excel_export import (
    export_data_with_axb,
    export_ols_separate_sheets,
    export_ols_axb_summary,
    export_ols_beta_se_for_bayesian,
    export_bayesian_separate_sheets,
    export_bayesian_axb_summary,
    export_model_run_log,
    export_run_configuration
)

def run_test():
    print("=== STARTING SYNTHETIC DATA END-TO-END TEST ===")
    
    # 1. Generate synthetic dataset
    print("\n1. Generating synthetic dataset with 14 variables and 100 observations...")
    df = generate_synthetic_dataset(num_obs=100, seed=1234)
    print(f"Dataset generated. Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    # Save the synthetic dataset as an Excel file for Streamlit usage
    synthetic_path = "synthetic_media_data.xlsx"
    df.to_excel(synthetic_path, index=False)
    print(f"Saved synthetic dataset to {synthetic_path} for testing the UI.")
    
    # 2. Configure variables
    dep_var = "Awareness"
    exclude_cols = ["Week"]
    ind_vars = [col for col in df.columns if col not in [dep_var] + exclude_cols]
    print(f"Dependent Variable: {dep_var}")
    print(f"Independent Variables count: {len(ind_vars)}")
    
    # 3. Validate
    validate_dependent_variable(df, dep_var)
    validate_independent_variables(df, ind_vars, dep_var)
    print("Validation passed.")
    
    # 4. Generate combinations and AXB columns
    print("\n2. Generating pairwise combinations...")
    pairs = generate_combinations(ind_vars)
    print(f"Expected combinations (14C2): {len(pairs)}")
    
    print("Generating AXB interaction columns...")
    processed_df, axb_cols = create_axb_variables(df, pairs)
    print(f"Processed dataset shape: {processed_df.shape}")
    print(f"AXB columns count: {len(axb_cols)}")
    
    # Export AXB dataset
    path_01 = export_data_with_axb(processed_df)
    print(f"Exported data with AXB columns to {path_01}")
    
    # 5. Run OLS Analysis
    print("\n3. Running OLS models for all 91 combinations...")
    # Setup simple console progress logger
    def ols_log(curr, total, name):
        if curr % 10 == 0 or curr == total:
            print(f"OLS Progress: {curr}/{total} - {name}")
            
    ols_results = run_all_ols_models(processed_df, dep_var, pairs, progress_callback=ols_log)
    ols_success = sum(1 for r in ols_results.values() if r["status"] == "SUCCESS")
    print(f"OLS Analysis complete. Successes: {ols_success}/{len(pairs)}")
    
    # Export OLS results
    path_02 = export_ols_separate_sheets(ols_results, pairs)
    path_03 = export_ols_axb_summary(ols_results, pairs)
    path_04 = export_ols_beta_se_for_bayesian(ols_results, pairs)
    print(f"Exported OLS sheets to: {path_02}, {path_03}, {path_04}")
    
    # 6. Run Bayesian Analysis
    # To keep testing quick, we use Quick Test settings: chains=1, draws=100, tune=100
    bayesian_settings = {
        "intercept_mean": 0.0,
        "intercept_variance": 1000000.0,
        "prior_variance": 1000.0,
        "sigma_prior_scale": 1000.0,
        "chains": 1,
        "draws": 100,
        "tune": 100,
        "target_accept": 0.9,
        "seed": 1234,
        "cores": 1
    }
    print("\n4. Running Bayesian models using OLS priors (Quick Test Mode)...")
    def bay_log(curr, total, name):
        if curr % 10 == 0 or curr == total:
            print(f"Bayesian Progress: {curr}/{total} - {name}")
            
    bay_results = run_all_bayesian_models(processed_df, dep_var, pairs, ols_results, bayesian_settings, progress_callback=bay_log)
    bay_success = sum(1 for r in bay_results.values() if r["status"] == "SUCCESS")
    print(f"Bayesian Analysis complete. Successes: {bay_success}/{len(pairs)}")
    
    # Export Bayesian results
    path_05 = export_bayesian_separate_sheets(bay_results, pairs)
    path_06 = export_bayesian_axb_summary(bay_results, pairs)
    print(f"Exported Bayesian sheets to: {path_05}, {path_06}")
    
    # 7. Export Run Log and Configuration
    path_07 = export_model_run_log(ols_results, bay_results, pairs)
    
    config_dict = {
        "Input file": "synthetic_media_data.xlsx",
        "Input sheet": "Sheet1",
        "Dependent variable": dep_var,
        "Independent variables": ind_vars,
        "Number of variables": len(ind_vars),
        "Number of combinations": len(pairs),
        "Prior variance (V)": bayesian_settings["prior_variance"],
        "Intercept mean": bayesian_settings["intercept_mean"],
        "Intercept variance": bayesian_settings["intercept_variance"],
        "Sigma prior scale": bayesian_settings["sigma_prior_scale"],
        "Chains": bayesian_settings["chains"],
        "Iterations (draws)": bayesian_settings["draws"],
        "Warmup (tune)": bayesian_settings["tune"],
        "Target acceptance": bayesian_settings["target_accept"],
        "Seed": bayesian_settings["seed"]
    }
    path_08 = export_run_configuration(config_dict)
    print(f"Exported run log and config to: {path_07}, {path_08}")
    
    print("\n=== SYNTHETIC DATA END-TO-END TEST SUCCESSFUL! ===")

if __name__ == "__main__":
    run_test()
