import pytest
import pandas as pd
import numpy as np
from src.ols_analysis import run_ols_model
from src.bayesian_analysis import run_bayesian_model

def test_run_bayesian_model():
    np.random.seed(42)
    x1 = np.random.normal(size=25)
    x2 = np.random.normal(size=25)
    x1_x2 = x1 * x2
    y = 3.0 + 1.5 * x1 - 2.0 * x2 + 0.5 * x1_x2 + np.random.normal(scale=0.1, size=25)
    
    df = pd.DataFrame({
        "Y": y,
        "X1": x1,
        "X2": x2,
        "X1_X2": x1_x2
    })
    
    # Get OLS estimates
    ols_res = run_ols_model(df, "Y", "X1", "X2", "X1_X2")
    assert ols_res["status"] == "SUCCESS"
    ols_coefs = ols_res["coefficients"]
    
    # Run Bayesian model with small MCMC settings for speed
    bayesian_settings = {
        "intercept_mean": 0.0,
        "intercept_variance": 1000000.0,
        "prior_variance": 1000.0,
        "sigma_prior_scale": 1000.0,
        "chains": 1,
        "draws": 100,
        "tune": 100,
        "target_accept": 0.8,
        "seed": 1234,
        "cores": 1
    }
    
    bay_res = run_bayesian_model(
        df=df,
        dep_var="Y",
        var_a="X1",
        var_b="X2",
        var_axb="X1_X2",
        ols_coefs=ols_coefs,
        **bayesian_settings
    )
    
    assert bay_res["status"] == "SUCCESS"
    assert "Intercept" in bay_res["parameters"]
    assert "b_X1" in bay_res["parameters"]
    assert "b_X2" in bay_res["parameters"]
    assert "b_X1_X2" in bay_res["parameters"]
    assert "sigma" in bay_res["parameters"]
    
    # Check that estimates are reasonable numbers
    for param in bay_res["parameters"].values():
        assert np.isfinite(param["Estimate"])
        assert np.isfinite(param["Est.Error"])
        assert np.isfinite(param["Q2.5"])
        assert np.isfinite(param["Q97.5"])
        assert param["Q2.5"] <= param["Q97.5"]

def test_run_all_bayesian_models_parallel():
    from src.ols_analysis import run_all_ols_models
    from src.bayesian_analysis import run_all_bayesian_models

    np.random.seed(42)
    x1 = np.random.normal(size=30)
    x2 = np.random.normal(size=30)
    x3 = np.random.normal(size=30)
    y = 2.0 + 1.0 * x1 + 0.5 * x2 - 1.5 * x3 + np.random.normal(scale=0.2, size=30)

    df = pd.DataFrame({"Y": y, "X1": x1, "X2": x2, "X3": x3})
    df["X1_X2"] = df["X1"] * df["X2"]
    df["X1_X3"] = df["X1"] * df["X3"]
    df["X2_X3"] = df["X2"] * df["X3"]

    pairs = [("X1", "X2"), ("X1", "X3"), ("X2", "X3")]
    base_vars = ["X1", "X2", "X3"]

    ols_results = run_all_ols_models(df, "Y", pairs)

    bayesian_settings = {
        "intercept_mean": 0.0,
        "intercept_variance": 1000.0,
        "prior_variance": 100.0,
        "sigma_prior_scale": 100.0,
        "chains": 1,
        "draws": 100,
        "tune": 100,
        "target_accept": 0.8,
        "seed": 1234,
        "cores": 1
    }

    res_seq = run_all_bayesian_models(
        df=df, dep_var="Y", pairs=pairs, ols_results=ols_results,
        bayesian_settings=bayesian_settings, base_variables=base_vars,
        n_workers=1
    )

    res_par = run_all_bayesian_models(
        df=df, dep_var="Y", pairs=pairs, ols_results=ols_results,
        bayesian_settings=bayesian_settings, base_variables=base_vars,
        n_workers=2
    )

    assert set(res_seq.keys()) == set(res_par.keys())

    for model_name in res_seq.keys():
        m_seq = res_seq[model_name]
        m_par = res_par[model_name]

        assert m_seq["status"] == m_par["status"]

        if m_seq["status"] == "SUCCESS":
            params_seq = m_seq["parameters"]
            params_par = m_par["parameters"]

            assert set(params_seq.keys()) == set(params_par.keys())

            for p_name in params_seq.keys():
                est_seq = params_seq[p_name]["Estimate"]
                est_par = params_par[p_name]["Estimate"]
                # Sanity tolerance check between sequential and parallel runs
                assert np.isclose(est_seq, est_par, atol=0.5)
