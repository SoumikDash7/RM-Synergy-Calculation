import pytest
import pandas as pd
import numpy as np
from src.data_processing import detect_numeric_variables

def test_detect_numeric_variables():
    # Construct a dummy DataFrame with mixed types
    data = {
        "Numeric1": [1.0, 2.0, 3.5, 4.0],
        "Numeric2": [10, 20, 30, 40],
        "Text": ["a", "b", "c", "d"],
        "NumericWithMissing": [1.0, np.nan, 3.0, 4.0],
        "TextWithNumbers": ["1", "2.5", "3.0", "four"],  # Mixed text/numeric
        "Constant": [5, 5, 5, 5]
    }
    df = pd.DataFrame(data)
    
    numeric_cols = detect_numeric_variables(df)
    
    assert "Numeric1" in numeric_cols
    assert "Numeric2" in numeric_cols
    assert "NumericWithMissing" in numeric_cols
    assert "Constant" in numeric_cols
    assert "Text" not in numeric_cols
    # "TextWithNumbers" might be parsed if converted, let's verify behavior
