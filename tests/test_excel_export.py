import pytest
import os
import openpyxl
from src.excel_export import make_unique_sheet_name, export_ols_separate_sheets, export_bayesian_separate_sheets

def test_make_unique_sheet_name():
    used = set()
    name1 = make_unique_sheet_name("LongVariableNamePrefix_TargetVariable1_Interaction", used)
    name2 = make_unique_sheet_name("LongVariableNamePrefix_TargetVariable1_Interaction", used)
    name3 = make_unique_sheet_name("LongVariableNamePrefix_TargetVariable1_Interaction", used)

    assert len(name1) <= 31
    assert len(name2) <= 31
    assert len(name3) <= 31
    assert name1 != name2
    assert name2 != name3
    assert name1 == "LongVariableNamePrefix_TargetVa"
    assert name2 == "LongVariableNamePrefix_Target~1"
    assert name3 == "LongVariableNamePrefix_Target~2"

def test_export_ols_separate_sheets_collision(tmp_path):
    var_a = "LongMarketingChannelVariableNameAlpha"
    var_b1 = "LongMarketingChannelVariableNameBeta1"
    var_b2 = "LongMarketingChannelVariableNameBeta2"
    
    pair1 = (var_a, var_b1)
    pair2 = (var_a, var_b2)
    pairs = [pair1, pair2]

    model1_name = f"{var_a}_{var_b1}"
    model2_name = f"{var_a}_{var_b2}"

    fake_ols_res = {
        "status": "SUCCESS",
        "coefficients": {"const": 1.0, var_a: 0.5, var_b1: 0.2, var_b2: 0.3, model1_name: 0.01, model2_name: 0.02},
        "standard_errors": {"const": 0.1, var_a: 0.05, var_b1: 0.02, var_b2: 0.03, model1_name: 0.001, model2_name: 0.002},
        "t_values": {"const": 10.0, var_a: 10.0, var_b1: 10.0, var_b2: 10.0, model1_name: 10.0, model2_name: 10.0},
        "p_values": {"const": 0.01, var_a: 0.01, var_b1: 0.01, var_b2: 0.01, model1_name: 0.01, model2_name: 0.01},
        "r2": 0.9,
        "adjusted_r2": 0.88,
        "n": 100
    }

    ols_results = {
        model1_name: fake_ols_res,
        model2_name: fake_ols_res
    }

    out_file = export_ols_separate_sheets(ols_results, pairs, output_dir=str(tmp_path))
    wb = openpyxl.load_workbook(out_file)
    sheets = wb.sheetnames

    assert len(sheets) == 2
    assert sheets[0] != sheets[1]
    for s in sheets:
        assert len(s) <= 31

def test_export_bayesian_separate_sheets_collision(tmp_path):
    var_a = "LongMarketingChannelVariableNameAlpha"
    var_b1 = "LongMarketingChannelVariableNameBeta1"
    var_b2 = "LongMarketingChannelVariableNameBeta2"
    
    pair1 = (var_a, var_b1)
    pair2 = (var_a, var_b2)
    pairs = [pair1, pair2]

    model1_name = f"{var_a}_{var_b1}"
    model2_name = f"{var_a}_{var_b2}"

    fake_bayesian_res = {
        "status": "SUCCESS",
        "parameters": {
            "Intercept": {"Estimate": 1.0, "Est.Error": 0.1, "Q2.5": 0.8, "Q97.5": 1.2},
            f"b_{var_a}": {"Estimate": 0.5, "Est.Error": 0.05, "Q2.5": 0.4, "Q97.5": 0.6},
            f"b_{var_b1}": {"Estimate": 0.2, "Est.Error": 0.02, "Q2.5": 0.16, "Q97.5": 0.24},
            f"b_{var_b2}": {"Estimate": 0.3, "Est.Error": 0.03, "Q2.5": 0.24, "Q97.5": 0.36},
            f"b_{model1_name}": {"Estimate": 0.01, "Est.Error": 0.001, "Q2.5": 0.008, "Q97.5": 0.012},
            f"b_{model2_name}": {"Estimate": 0.02, "Est.Error": 0.002, "Q2.5": 0.016, "Q97.5": 0.024},
        },
        "n": 100
    }

    bayesian_results = {
        model1_name: fake_bayesian_res,
        model2_name: fake_bayesian_res
    }

    out_file = export_bayesian_separate_sheets(bayesian_results, pairs, output_dir=str(tmp_path))
    wb = openpyxl.load_workbook(out_file)
    sheets = wb.sheetnames

    assert len(sheets) == 2
    assert sheets[0] != sheets[1]
    for s in sheets:
        assert len(s) <= 31

def test_export_synergy_beta_input_with_pvalue(tmp_path):
    import pandas as pd
    from src.excel_export import export_synergy_beta_input

    var_a = "YTCTV"
    var_b = "DigDisplay"
    model_name = f"{var_a}_{var_b}"
    pairs = [(var_a, var_b)]

    df = pd.DataFrame({
        "Week": ["2026-W01", "2026-W02"],
        var_a: [10.0, 20.0],
        var_b: [5.0, 15.0],
        model_name: [50.0, 300.0]
    })

    bayesian_results = {
        model_name: {
            "status": "SUCCESS",
            "parameters": {
                f"b_{var_a}": {"Estimate": 0.131},
                f"b_{var_b}": {"Estimate": 0.597},
                f"b_{model_name}": {"Estimate": -3.163},
            }
        }
    }

    ols_results = {
        model_name: {
            "status": "SUCCESS",
            "p_values": {
                "const": 0.001,
                var_a: 0.05,
                var_b: 0.02,
                model_name: 0.0042
            }
        }
    }

    file_path, failed = export_synergy_beta_input(
        bayesian_results=bayesian_results,
        pairs=pairs,
        processed_df=df,
        vintage_col="Week",
        output_dir=str(tmp_path),
        ols_results=ols_results
    )

    assert os.path.exists(file_path)
    assert len(failed) == 0

    exported_df = pd.read_excel(file_path)
    assert "Indep.P.Value of Var AxB" in exported_df.columns
    assert exported_df.loc[0, "Indep.P.Value of Var AxB"] == 0.0042
    assert exported_df.loc[0, "Variable AB"] == model_name

