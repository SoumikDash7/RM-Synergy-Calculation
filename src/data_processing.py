import pandas as pd
import numpy as np
import os

def get_sheet_names(file_path):
    """
    Returns sheet names if it is an Excel file, or None if it's CSV.
    """
    _, ext = os.path.splitext(file_path)
    if ext.lower() in ['.xlsx', '.xls']:
        try:
            xl = pd.ExcelFile(file_path)
            return xl.sheet_names
        except Exception as e:
            raise ValueError(f"Error reading Excel sheets: {str(e)}")
    return None

def load_data(file_path, sheet_name=None):
    """
    Loads data from .xlsx, .xls, or .csv.
    """
    _, ext = os.path.splitext(file_path)
    try:
        if ext.lower() in ['.xlsx', '.xls']:
            if sheet_name:
                df = pd.read_excel(file_path, sheet_name=sheet_name)
            else:
                df = pd.read_excel(file_path)
        elif ext.lower() == '.csv':
            df = pd.read_csv(file_path)
        else:
            raise ValueError("Unsupported file format. Please upload .xlsx, .xls, or .csv.")
        
        # Strip string values and column headers
        df.columns = [str(col).strip() for col in df.columns]
        
        return df
    except Exception as e:
        raise ValueError(f"Failed to load dataset: {str(e)}")

def detect_numeric_variables(df):
    """
    Automatically detects columns with numeric data types.
    """
    numeric_cols = []
    for col in df.columns:
        # Check if the column has numeric dtype or can be converted to numeric
        if pd.api.types.is_numeric_dtype(df[col]):
            numeric_cols.append(col)
        else:
            # Check if converting to numeric results in reasonable amount of non-NaN values
            converted = pd.to_numeric(df[col], errors='coerce')
            if not converted.isna().all():
                numeric_cols.append(col)
    return numeric_cols
