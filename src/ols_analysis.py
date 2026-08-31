import pandas as pd
import numpy as np
import statsmodels.api as sm
from src.validation import detect_zero_variance_variables

def run_ols_model(df, dep_var, var_a, var_b, var_axb):
    """
    Runs a single OLS model: Y ~ A + B + AXB (with constant).
    Uses complete cases for the specific variables in the model.
    """
    try:
        # Create model subset and drop missing values
        model_cols = [dep_var, var_a, var_b, var_axb]
        model_df = df[model_cols].dropna()
        
        n_obs = len(model_df)
        if n_obs < 5:  # We need enough degrees of freedom (4 coefficients + some residuals)
            return {
                "status": "FAILED",
                "error_message": f"Insufficient observations after dropping missing values. N = {n_obs} (minimum 5 required)."
            }
            
        # Detect zero-variance columns in complete cases
        zero_var_cols = detect_zero_variance_variables(model_df, [var_a, var_b, var_axb])
        if zero_var_cols:
            return {
                "status": "FAILED",
                "error_message": f"Zero variance detected in variables after complete cases drop: {', '.join(zero_var_cols)}."
            }
            
        # Set up independent variables
        X = model_df[[var_a, var_b, var_axb]]
        X = sm.add_constant(X)
        y = model_df[dep_var]
        
        # Fit model
        model = sm.OLS(y, X).fit()
        
        # Extract coefficients
        # Statsmodels uses 'const' for the added constant
        if 'const' not in model.params:
            return {
                "status": "FAILED",
                "error_message": "OLS model fit did not return an intercept."
            }
            
        coefficients = {
            "const": model.params['const'],
            var_a: model.params[var_a],
            var_b: model.params[var_b],
            var_axb: model.params[var_axb]
        }
        
        standard_errors = {
            "const": model.bse['const'],
            var_a: model.bse[var_a],
            var_b: model.bse[var_b],
            var_axb: model.bse[var_axb]
        }
        
        t_values = {
            "const": model.tvalues['const'],
            var_a: model.tvalues[var_a],
            var_b: model.tvalues[var_b],
            var_axb: model.tvalues[var_axb]
        }
        
        p_values = {
            "const": model.pvalues['const'],
            var_a: model.pvalues[var_a],
            var_b: model.pvalues[var_b],
            var_axb: model.pvalues[var_axb]
        }
        
        return {
            "status": "SUCCESS",
            "coefficients": coefficients,
            "standard_errors": standard_errors,
            "t_values": t_values,
            "p_values": p_values,
            "r2": model.rsquared,
            "adjusted_r2": model.rsquared_adj,
            "n": n_obs
        }
        
    except Exception as e:
        return {
            "status": "FAILED",
            "error_message": f"OLS fitting error: {str(e)}"
        }

def run_all_ols_models(df, dep_var, pairs, progress_callback=None):
    """
    Runs OLS models for all pairs.
    progress_callback can be a function that takes (current_index, total_count, model_name)
    """
    results = {}
    total = len(pairs)
    
    for idx, (var_a, var_b) in enumerate(pairs):
        var_axb = f"{var_a}_{var_b}"
        model_name = var_axb
        
        if progress_callback:
            progress_callback(idx + 1, total, model_name)
            
        res = run_ols_model(df, dep_var, var_a, var_b, var_axb)
        results[model_name] = res
        
    return results
