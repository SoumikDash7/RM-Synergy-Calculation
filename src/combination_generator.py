import itertools
import math
import pandas as pd

def generate_combinations(variables):
    """
    Generates all unique pairwise combinations of variables (nC2).
    Keeps a deterministic order.
    """
    # Use combinations to get unique pairs (A, B)
    # This automatically guarantees each pair occurs exactly once, and
    # A_B is generated but not B_A (where A comes before B in the input list).
    pairs = list(itertools.combinations(variables, 2))
    return pairs

def calculate_expected_combinations(n):
    """
    Calculates nC2 = n! / (2! * (n-2)!)
    """
    if n < 2:
        return 0
    return math.comb(n, 2)

def create_axb_variables(df, pairs):
    """
    Generates interaction columns for each pair in the dataframe.
    AXB = A * B
    """
    processed_df = df.copy()
    generated_cols = []
    
    for var_a, var_b in pairs:
        # Create interaction term name in consistent format
        col_name = f"{var_a}_{var_b}"
        
        # Literal multiplication
        # We handle potential non-numeric data gracefully by converting columns to numeric
        a_numeric = pd.to_numeric(processed_df[var_a], errors='coerce')
        b_numeric = pd.to_numeric(processed_df[var_b], errors='coerce')
        
        processed_df[col_name] = a_numeric * b_numeric
        generated_cols.append(col_name)
        
    return processed_df, generated_cols
