import numpy as np
import pandas as pd

def validate_dependent_variable(df, dep_var):
    """
    Validates if the dependent variable exists in the dataframe and is numeric.
    Raises ValueError with descriptive messages if validation fails.
    """
    if dep_var not in df.columns:
        available_cols = ", ".join(list(df.columns[:20])) + ("..." if len(df.columns) > 20 else "")
        raise ValueError(
            f"ERROR: The selected dependent variable '{dep_var}' does not exist in the uploaded dataset.\n\n"
            f"Available columns:\n{available_cols}"
        )
    
    # Check if column is numeric
    col_series = df[dep_var]
    non_null_series = col_series.dropna()
    if len(non_null_series) == 0:
        raise ValueError(f"ERROR: Dependent variable '{dep_var}' contains only missing values.")
    
    try:
        pd.to_numeric(non_null_series)
    except Exception:
        raise ValueError(f"ERROR: Dependent variable '{dep_var}' is not numeric and cannot be parsed as numeric.")

def validate_independent_variables(df, ind_vars, dep_var):
    """
    Validates independent variables.
    """
    if not ind_vars:
        raise ValueError("ERROR: No independent variables selected.")
        
    if len(ind_vars) < 2:
        raise ValueError(
            f"ERROR: At least 2 independent variables are required to generate pairwise combinations. "
            f"Currently selected: {len(ind_vars)} ({', '.join(ind_vars)})."
        )
        
    for var in ind_vars:
        if var == dep_var:
            raise ValueError(f"ERROR: The independent variable '{var}' cannot be the same as the dependent variable.")
        if var not in df.columns:
            raise ValueError(f"ERROR: The selected independent variable '{var}' does not exist in the dataset.")
            
        # Check if numeric
        col_series = df[var].dropna()
        if len(col_series) == 0:
            raise ValueError(f"ERROR: Selected variable '{var}' contains only missing values.")
        try:
            pd.to_numeric(col_series)
        except Exception:
            raise ValueError(f"ERROR: Variable '{var}' is not numeric.")
            
    # Check for duplicate names
    if len(ind_vars) != len(set(ind_vars)):
        duplicates = set([x for x in ind_vars if ind_vars.count(x) > 1])
        raise ValueError(f"ERROR: Duplicate independent variables selected: {', '.join(duplicates)}")

def detect_zero_variance_variables(df, columns):
    """
    Detects variables with zero variance (constant values).
    Returns a list of variables with zero variance.
    """
    zero_var_cols = []
    for col in columns:
        series = pd.to_numeric(df[col], errors='coerce').dropna()
        if len(series) <= 1:
            zero_var_cols.append(col)
        elif series.nunique() == 1:
            zero_var_cols.append(col)
    return zero_var_cols

def validate_before_bayesian(ols_result, var_a, var_b, var_axb):
    """
    Validates OLS coefficients before running PyMC.
    """
    if ols_result is None or ols_result.get("status") == "FAILED":
        return False, "Corresponding OLS model failed."
        
    beta_vals = ols_result.get("coefficients", {})
    
    # Required keys in coefficients
    required_params = ['const', var_a, var_b, var_axb]
    for param in required_params:
        if param not in beta_vals:
            return False, f"Parameter '{param}' does not exist in OLS coefficients."
        val = beta_vals[param]
        if val is None or pd.isna(val) or not np.isfinite(val):
            return False, f"OLS coefficient for '{param}' is NA or infinite."
            
    return True, "Success"
