import os
import pandas as pd
import numpy as np
from openpyxl.utils import get_column_letter
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side

def ensure_output_dir(output_dir="outputs"):
    """
    Ensures that the output directory exists.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    return output_dir

def export_data_with_axb(df, output_dir="outputs"):
    """
    Exports the dataset containing AXB variables to Excel.
    File: 01_Data_With_AXB_Combinations.xlsx
    """
    ensure_output_dir(output_dir)
    path = os.path.join(output_dir, "01_Data_With_AXB_Combinations.xlsx")
    df.to_excel(path, index=False)
    return path

def make_unique_sheet_name(name, used_names, max_len=31):
    """
    Truncates name to max_len and de-duplicates against used_names
    by appending a short numeric suffix if needed. Mutates used_names
    (adds the returned name) so callers can pass the same set across
    a whole export loop.
    """
    base = name[:max_len]
    if base not in used_names:
        used_names.add(base)
        return base
    # Reserve room for a suffix like "~1", "~2", ...
    for i in range(1, 1000):
        suffix = f"~{i}"
        candidate = name[: max_len - len(suffix)] + suffix
        if candidate not in used_names:
            used_names.add(candidate)
            return candidate
    raise ValueError(f"Could not generate a unique sheet name for '{name}' after 999 attempts.")

def export_ols_separate_sheets(ols_results, pairs, output_dir="outputs"):
    """
    Exports OLS results with one sheet per successful model.
    File: 02_OLS_Separate_Sheets.xlsx
    """
    ensure_output_dir(output_dir)
    path = os.path.join(output_dir, "02_OLS_Separate_Sheets.xlsx")
    
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        # Create a dummy sheet if there are no models (Excel requires at least one sheet)
        has_success = False
        used_names = set()
        
        for var_a, var_b in pairs:
            model_name = f"{var_a}_{var_b}"
            res = ols_results.get(model_name)
            
            if res and res.get("status") == "SUCCESS":
                has_success = True
                coefs = res["coefficients"]
                ses = res["standard_errors"]
                t_vals = res["t_values"]
                p_vals = res["p_values"]
                r2 = res["r2"]
                adj_r2 = res["adjusted_r2"]
                n_obs = res["n"]
                
                rows_data = []
                for var in [var_a, var_b, model_name]:
                    rows_data.append({
                        "Variable": var,
                        "Intercept.Coefficient": coefs["const"],
                        "Intercept.P.Value": p_vals["const"],
                        "Indep.Coefficient": coefs[var],
                        "Indep.Standard.Error": ses[var],
                        "Indep.T.Value": t_vals[var],
                        "Indep.P.Value": p_vals[var],
                        "R2": r2,
                        "Adjusted.R2": adj_r2,
                        "N": n_obs
                    })
                
                sheet_df = pd.DataFrame(rows_data)
                
                # Excel sheet names have a limit of 31 characters and must be unique
                sheet_name = make_unique_sheet_name(model_name, used_names)
                sheet_df.to_excel(writer, sheet_name=sheet_name, index=False)
                
        if not has_success:
            # Write an empty sheet if there were no successful models
            pd.DataFrame([{"Message": "No models succeeded"}]).to_excel(writer, sheet_name="No_Models", index=False)
            
    return path

def export_ols_axb_summary(ols_results, pairs, output_dir="outputs"):
    """
    Exports OLS AXB summary (one row per AXB interaction term).
    File: 03_OLS_AXB_Summary.xlsx
    """
    ensure_output_dir(output_dir)
    path = os.path.join(output_dir, "03_OLS_AXB_Summary.xlsx")
    
    summary_data = []
    for var_a, var_b in pairs:
        model_name = f"{var_a}_{var_b}"
        res = ols_results.get(model_name)
        
        if res and res.get("status") == "SUCCESS":
            coefs = res["coefficients"]
            ses = res["standard_errors"]
            t_vals = res["t_values"]
            p_vals = res["p_values"]
            
            summary_data.append({
                "Variable.AXB": model_name,
                "Intercept.Coefficient": coefs["const"],
                "Intercept.P.Value": p_vals["const"],
                "Indep.Coefficient": coefs[model_name],
                "Indep.Standard.Error": ses[model_name],
                "Indep.T.Value": t_vals[model_name],
                "Indep.P.Value": p_vals[model_name],
                "R2": res["r2"],
                "Adjusted.R2": res["adjusted_r2"],
                "N": res["n"]
            })
            
    if summary_data:
        summary_df = pd.DataFrame(summary_data)
    else:
        summary_df = pd.DataFrame(columns=[
            "Variable.AXB", "Intercept.Coefficient", "Intercept.P.Value", 
            "Indep.Coefficient", "Indep.Standard.Error", "Indep.T.Value", "Indep.P.Value", 
            "R2", "Adjusted.R2", "N"
        ])
        
    summary_df.to_excel(path, index=False)
    return path

def export_ols_beta_se_for_bayesian(ols_results, pairs, output_dir="outputs"):
    """
    Exports Beta and SE values for OLS models (3 rows per model).
    File: 04_OLS_Beta_SE_For_Bayesian.xlsx
    """
    ensure_output_dir(output_dir)
    path = os.path.join(output_dir, "04_OLS_Beta_SE_For_Bayesian.xlsx")
    
    rows = []
    for var_a, var_b in pairs:
        model_name = f"{var_a}_{var_b}"
        res = ols_results.get(model_name)
        
        if res and res.get("status") == "SUCCESS":
            coefs = res["coefficients"]
            ses = res["standard_errors"]
            
            for var in [var_a, var_b, model_name]:
                rows.append({
                    "Model": model_name,
                    "Variable": var,
                    "Beta": coefs[var],
                    "Standard_Error": ses[var]
                })
                
    if rows:
        df_out = pd.DataFrame(rows)
    else:
        df_out = pd.DataFrame(columns=["Model", "Variable", "Beta", "Standard_Error"])
        
    df_out.to_excel(path, index=False)
    return path

def export_bayesian_separate_sheets(bayesian_results, pairs, output_dir="outputs"):
    """
    Exports Bayesian results with one sheet per model.
    File: 05_Bayesian_Separate_Sheets.xlsx
    """
    ensure_output_dir(output_dir)
    path = os.path.join(output_dir, "05_Bayesian_Separate_Sheets.xlsx")
    
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        has_success = False
        used_names = set()
        
        for var_a, var_b in pairs:
            model_name = f"{var_a}_{var_b}"
            res = bayesian_results.get(model_name)
            
            if res and res.get("status") == "SUCCESS":
                has_success = True
                params = res["parameters"]
                n_obs = res["n"]
                
                rows_data = []
                for p_name, stats in params.items():
                    rows_data.append({
                        "Parameter": p_name,
                        "Estimate": stats["Estimate"],
                        "Est.Error": stats["Est.Error"],
                        "Q2.5": stats["Q2.5"],
                        "Q97.5": stats["Q97.5"],
                        "N": n_obs
                    })
                    
                sheet_df = pd.DataFrame(rows_data)
                sheet_name = make_unique_sheet_name(model_name, used_names)
                sheet_df.to_excel(writer, sheet_name=sheet_name, index=False)
                
        if not has_success:
            pd.DataFrame([{"Message": "No Bayesian models succeeded"}]).to_excel(writer, sheet_name="No_Models", index=False)
            
    return path

def export_bayesian_axb_summary(bayesian_results, pairs, output_dir="outputs"):
    """
    Exports Bayesian AXB Summary (one row per model).
    File: 06_Bayesian_AXB_Summary.xlsx
    """
    ensure_output_dir(output_dir)
    path = os.path.join(output_dir, "06_Bayesian_AXB_Summary.xlsx")
    
    summary_data = []
    for var_a, var_b in pairs:
        model_name = f"{var_a}_{var_b}"
        res = bayesian_results.get(model_name)
        
        if res and res.get("status") == "SUCCESS":
            params = res["parameters"]
            
            summary_data.append({
                "Variable_A": var_a,
                "Variable_B": var_b,
                "Variable_AB": model_name,
                
                "Estimate_A": params[f"b_{var_a}"]["Estimate"],
                "Estimate_B": params[f"b_{var_b}"]["Estimate"],
                "Estimate_AB": params[f"b_{model_name}"]["Estimate"],
                
                "Est_Error_A": params[f"b_{var_a}"]["Est.Error"],
                "Est_Error_B": params[f"b_{var_b}"]["Est.Error"],
                "Est_Error_AB": params[f"b_{model_name}"]["Est.Error"],
                
                "Q2.5_A": params[f"b_{var_a}"]["Q2.5"],
                "Q97.5_A": params[f"b_{var_a}"]["Q97.5"],
                "Q2.5_B": params[f"b_{var_b}"]["Q2.5"],
                "Q97.5_B": params[f"b_{var_b}"]["Q97.5"],
                "Q2.5_AB": params[f"b_{model_name}"]["Q2.5"],
                "Q97.5_AB": params[f"b_{model_name}"]["Q97.5"],
                "N": res["n"]
            })
            
    if summary_data:
        summary_df = pd.DataFrame(summary_data)
    else:
        summary_df = pd.DataFrame(columns=[
            "Variable_A", "Variable_B", "Variable_AB",
            "Estimate_A", "Estimate_B", "Estimate_AB",
            "Est_Error_A", "Est_Error_B", "Est_Error_AB",
            "Q2.5_A", "Q97.5_A", "Q2.5_B", "Q97.5_B", "Q2.5_AB", "Q97.5_AB", "N"
        ])
        
    summary_df.to_excel(path, index=False)
    return path

def export_model_run_log(ols_results, bayesian_results, pairs, output_dir="outputs"):
    """
    Exports a comprehensive log of the run.
    File: 07_Model_Run_Log.xlsx
    """
    ensure_output_dir(output_dir)
    path = os.path.join(output_dir, "07_Model_Run_Log.xlsx")
    
    log_rows = []
    
    # OLS log
    for var_a, var_b in pairs:
        model_name = f"{var_a}_{var_b}"
        res = ols_results.get(model_name)
        if res:
            status = res.get("status")
            err_msg = res.get("error_message", "")
            log_rows.append({
                "Stage": "OLS",
                "Model": model_name,
                "Status": status,
                "Error_Message": err_msg
            })
        else:
            log_rows.append({
                "Stage": "OLS",
                "Model": model_name,
                "Status": "NOT RUN",
                "Error_Message": ""
            })
            
    # Bayesian log
    for var_a, var_b in pairs:
        model_name = f"{var_a}_{var_b}"
        res = bayesian_results.get(model_name)
        if res:
            status = res.get("status")
            err_msg = res.get("error_message", "")
            log_rows.append({
                "Stage": "Bayesian",
                "Model": model_name,
                "Status": status,
                "Error_Message": err_msg
            })
        else:
            log_rows.append({
                "Stage": "Bayesian",
                "Model": model_name,
                "Status": "NOT RUN",
                "Error_Message": "Skipped because OLS failed or pipeline stopped."
            })
            
    log_df = pd.DataFrame(log_rows)
    log_df.to_excel(path, index=False)
    return path

def export_run_configuration(config_dict, output_dir="outputs"):
    """
    Exports run configuration metadata.
    File: 08_Run_Configuration.xlsx
    """
    ensure_output_dir(output_dir)
    path = os.path.join(output_dir, "08_Run_Configuration.xlsx")
    
    rows = []
    for k, v in config_dict.items():
        if isinstance(v, list):
            v_str = ", ".join(map(str, v))
        else:
            v_str = str(v)
        rows.append({"Parameter": k, "Value": v_str})
        
    config_df = pd.DataFrame(rows)
    config_df.to_excel(path, index=False)
    return path


def export_synergy_beta_input(bayesian_results, pairs, processed_df, vintage_col, output_dir="outputs", ols_results=None):
    """
    Exports the Synergy Beta Input staging table.
    File: 09_Synergy_Beta_Input.xlsx
    Sheet: Synergy_Input

    One row per successful Bayesian model containing:
      - Variable A / B / AB  (from the master pairs list, same order as OLS/Bayesian)
      - Synergy A Beta        (Bayesian posterior mean for b_A)
      - Synergy B Beta        (Bayesian posterior mean for b_B)
      - Synergy A*B Beta      (Bayesian posterior mean for b_AXB)
      - A Input               (SUM of var_a column across all rows)
      - B Input               (SUM of var_b column across all rows)
      - A*B Input             (SUM of var_axb column across all rows — NOT SUM(A)*SUM(B))
      - Indep.P.Value         (OLS p-value for the AxB interaction variable)

    Parameters
    ----------
    bayesian_results : dict
        Output of run_all_bayesian_models(). Keyed by model_name (e.g. "YTCTV_DigDisplay").
    pairs : list of (str, str)
        Master ordered list of (var_a, var_b) tuples. Must be the same list used in OLS/Bayesian.
    processed_df : pd.DataFrame
        The full processed dataframe including AXB interaction columns.
    vintage_col : str
        Name of the column that identifies the vintage dimension.
        Used for validation only — aggregation is always a full-column SUM.
    output_dir : str
        Output directory (default: "outputs").
    ols_results : dict or None
        Output of run_all_ols_models(). Used to extract the interaction variable's OLS p-value.

    Returns
    -------
    tuple: (file_path: str, failed_models: list of str)
        file_path     — path to the written Excel file
        failed_models — list of model names that were skipped due to missing betas
    """
    ensure_output_dir(output_dir)
    path = os.path.join(output_dir, "09_Synergy_Beta_Input.xlsx")

    # ── Validate vintage column existence ──────────────────────────────────────
    if vintage_col not in processed_df.columns:
        raise ValueError(
            f"Vintage column '{vintage_col}' was not found in the processed dataframe. "
            f"Available columns: {list(processed_df.columns)}"
        )

    # ── Build the output rows ──────────────────────────────────────────────────
    COLUMNS = [
        "Variable A",
        "Variable B",
        "Variable AB",
        "Synergy A Beta",
        "Synergy B Beta",
        "Synergy A*B Beta",
        "A Input",
        "B Input",
        "A*B Input",
        "Indep.P.Value of Var AxB",
    ]

    output_rows = []
    failed_models = []

    for var_a, var_b in pairs:
        model_name = f"{var_a}_{var_b}"

        # ── 1. Check Bayesian status ───────────────────────────────────────────
        res = bayesian_results.get(model_name)
        if res is None or res.get("status") != "SUCCESS":
            # Already logged as FAILED in the Bayesian stage — skip silently
            continue

        params = res.get("parameters", {})

        # ── 2. Validate all three beta keys exist ─────────────────────────────
        key_a   = f"b_{var_a}"
        key_b   = f"b_{var_b}"
        key_axb = f"b_{model_name}"

        missing_keys = [k for k in [key_a, key_b, key_axb] if k not in params]
        if missing_keys:
            failed_models.append(
                f"{model_name} — missing Bayesian parameters: {', '.join(missing_keys)}"
            )
            continue

        # ── 3. Validate all three data columns exist ──────────────────────────
        missing_cols = [c for c in [var_a, var_b, model_name] if c not in processed_df.columns]
        if missing_cols:
            failed_models.append(
                f"{model_name} — missing dataframe columns: {', '.join(missing_cols)}"
            )
            continue

        # ── 4. Extract posterior means ─────────────────────────────────────────
        synergy_a_beta   = float(params[key_a]["Estimate"])
        synergy_b_beta   = float(params[key_b]["Estimate"])
        synergy_axb_beta = float(params[key_axb]["Estimate"])

        # ── 5. Aggregate input sums ────────────────────────────────────────────
        # A Input  = SUM of var_a  across the full vintage period
        # B Input  = SUM of var_b  across the full vintage period
        # A*B Input = SUM of the AXB product column (NOT SUM(A) × SUM(B))
        a_col_numeric   = pd.to_numeric(processed_df[var_a],    errors="coerce")
        b_col_numeric   = pd.to_numeric(processed_df[var_b],    errors="coerce")
        axb_col_numeric = pd.to_numeric(processed_df[model_name], errors="coerce")

        a_input   = float(a_col_numeric.sum())
        b_input   = float(b_col_numeric.sum())
        axb_input = float(axb_col_numeric.sum())

        # ── 6. Extract OLS Interaction (AxB) P-Value ──────────────────────────
        indep_p_val = np.nan
        if ols_results and isinstance(ols_results, dict):
            ols_res = ols_results.get(model_name)
            if ols_res and ols_res.get("status") == "SUCCESS":
                p_values = ols_res.get("p_values", {})
                if model_name in p_values:
                    indep_p_val = float(p_values[model_name])

        output_rows.append({
            "Variable A":               var_a,
            "Variable B":               var_b,
            "Variable AB":              model_name,
            "Synergy A Beta":           synergy_a_beta,
            "Synergy B Beta":           synergy_b_beta,
            "Synergy A*B Beta":         synergy_axb_beta,
            "A Input":                  a_input,
            "B Input":                  b_input,
            "A*B Input":                axb_input,
            "Indep.P.Value of Var AxB": indep_p_val,
        })

    # ── Build DataFrame ────────────────────────────────────────────────────────
    if output_rows:
        synergy_df = pd.DataFrame(output_rows, columns=COLUMNS)
    else:
        synergy_df = pd.DataFrame(columns=COLUMNS)

    # ── Write to Excel with formatting ─────────────────────────────────────────
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        synergy_df.to_excel(writer, sheet_name="Synergy_Input", index=False)

        ws = writer.sheets["Synergy_Input"]

        # Freeze the first row
        ws.freeze_panes = "A2"

        # Enable auto-filter on the header row
        ws.auto_filter.ref = ws.dimensions

        # Header styling — bold, dark blue background, white text, centred
        header_font  = Font(bold=True, color="FFFFFF", name="Calibri", size=11)
        header_fill  = PatternFill(fill_type="solid", fgColor="1E3C72")
        header_align = Alignment(horizontal="center", vertical="center", wrap_text=False)

        thin_border = Border(
            bottom=Side(style="thin", color="AAAAAA")
        )

        for col_idx, col_name in enumerate(COLUMNS, start=1):
            cell = ws.cell(row=1, column=col_idx)
            cell.font  = header_font
            cell.fill  = header_fill
            cell.alignment = header_align
            cell.border = thin_border

        # Data row formatting
        beta_cols  = {"Synergy A Beta", "Synergy B Beta", "Synergy A*B Beta"}
        input_cols = {"A Input", "B Input", "A*B Input"}
        text_cols  = {"Variable A", "Variable B", "Variable AB"}

        for row_idx in range(2, ws.max_row + 1):
            for col_idx, col_name in enumerate(COLUMNS, start=1):
                cell = ws.cell(row=row_idx, column=col_idx)

                if col_name in beta_cols:
                    # High precision for Bayesian posterior means
                    cell.number_format = "0.000000000"
                    cell.alignment = Alignment(horizontal="right")
                elif col_name in input_cols:
                    # Two decimal places for aggregated sums
                    cell.number_format = "#,##0.00"
                    cell.alignment = Alignment(horizontal="right")
                else:
                    cell.alignment = Alignment(horizontal="left")

                # Alternate row shading for readability
                if row_idx % 2 == 0:
                    cell.fill = PatternFill(fill_type="solid", fgColor="F0F4FF")

        # Auto-fit column widths based on header + data content
        for col_idx, col_name in enumerate(COLUMNS, start=1):
            col_letter = get_column_letter(col_idx)
            # Start with header length
            max_len = len(col_name) + 2

            for row_idx in range(2, ws.max_row + 1):
                cell_val = ws.cell(row=row_idx, column=col_idx).value
                if cell_val is not None:
                    cell_str_len = len(str(cell_val)) + 2
                    if cell_str_len > max_len:
                        max_len = cell_str_len

            ws.column_dimensions[col_letter].width = min(max_len, 40)

        # Row height for header
        ws.row_dimensions[1].height = 22

    return path, failed_models
