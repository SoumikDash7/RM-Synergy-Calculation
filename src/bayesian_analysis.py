import numpy as np
import pandas as pd
import pymc as pm

from src.prior_builder import (
    PriorConfig,
    resolve_priors,
    log_resolved_priors,
)


def run_bayesian_model(df, dep_var, var_a, var_b, var_axb, ols_coefs,
                       intercept_mean=0.0, intercept_variance=1000000.0,
                       prior_variance=1000.0, sigma_prior_scale=1000.0,
                       chains=4, draws=2000, tune=2000, target_accept=0.95,
                       seed=1234, cores=1,
                       # Per-variable prior parameters (new).
                       # When provided these take precedence over prior_variance.
                       # When None the function falls back to prior_variance for
                       # backward compatibility with callers that don't use the
                       # prior-builder path.
                       prior_mean_a=None, prior_sd_a=None,
                       prior_mean_b=None, prior_sd_b=None,
                       prior_mean_axb=None, prior_sd_axb=None):
    """
    Fits a Bayesian linear regression model using PyMC.
    OLS coefficients are used as prior means for beta A, beta B, and beta AXB.

    Prior resolution
    ----------------
    If per-variable prior_mean_* / prior_sd_* arguments are supplied (not None),
    they are used directly.  This is the path taken when run_all_bayesian_models()
    calls through the prior_builder.

    If they are None (e.g. when called directly for testing), the function
    reproduces the original behaviour: OLS coefficients as means and
    sqrt(prior_variance) as the common standard deviation for all variables.

    Parameters added (all keyword-only and default to None for backward compat)
    ---------------------------------------------------------------------------
    prior_mean_a   : float or None — prior mean for var_a coefficient
    prior_sd_a     : float or None — prior SD for var_a coefficient
    prior_mean_b   : float or None — prior mean for var_b coefficient
    prior_sd_b     : float or None — prior SD for var_b coefficient
    prior_mean_axb : float or None — prior mean for var_axb coefficient
    prior_sd_axb   : float or None — prior SD for var_axb coefficient
    """
    try:
        # Get complete cases subset
        model_cols = [dep_var, var_a, var_b, var_axb]
        model_df = df[model_cols].dropna()

        n_obs = len(model_df)
        if n_obs < 5:
            return {
                "status": "FAILED",
                "error_message": f"Insufficient observations after dropping missing values. N = {n_obs} (minimum 5 required)."
            }

        # ── Resolve prior means ──────────────────────────────────────────────
        # Fall back to OLS coefficient if no per-variable mean was supplied.
        _mean_a   = prior_mean_a   if prior_mean_a   is not None else ols_coefs[var_a]
        _mean_b   = prior_mean_b   if prior_mean_b   is not None else ols_coefs[var_b]
        _mean_axb = prior_mean_axb if prior_mean_axb is not None else ols_coefs[var_axb]

        # ── Resolve prior standard deviations ───────────────────────────────
        # Fall back to sqrt(prior_variance) if no per-variable SD was supplied
        # (preserves original constant-variance behaviour for direct callers).
        _fallback_sd = np.sqrt(prior_variance)
        _sd_a   = prior_sd_a   if prior_sd_a   is not None else _fallback_sd
        _sd_b   = prior_sd_b   if prior_sd_b   is not None else _fallback_sd
        _sd_axb = prior_sd_axb if prior_sd_axb is not None else _fallback_sd

        # Prior standard deviation for intercept (unchanged)
        intercept_sd = np.sqrt(intercept_variance)

        # Get data vectors
        y_data   = model_df[dep_var].values
        a_data   = model_df[var_a].values
        b_data   = model_df[var_b].values
        axb_data = model_df[var_axb].values

        with pm.Model() as model:
            # Intercept prior
            beta0 = pm.Normal('Intercept', mu=intercept_mean, sigma=intercept_sd)

            # NOTE: static internal names ('b_A', 'b_B', 'b_AB') do NOT enable
            # PyTensor graph/compilation reuse across separate pm.Model() calls —
            # each call below compiles a fresh graph. Naming here is purely for
            # readability/consistency in posterior extraction below.
            betaA  = pm.Normal('b_A',  mu=_mean_a,   sigma=_sd_a)
            betaB  = pm.Normal('b_B',  mu=_mean_b,   sigma=_sd_b)
            betaAB = pm.Normal('b_AB', mu=_mean_axb, sigma=_sd_axb)

            # Sigma prior
            sigma = pm.HalfNormal('sigma', sigma=sigma_prior_scale)

            # Mean function
            mu = beta0 + betaA * a_data + betaB * b_data + betaAB * axb_data

            # Likelihood
            y_obs = pm.Normal('Y_obs', mu=mu, sigma=sigma, observed=y_data)

            # Sample from posterior
            # Set compute_convergence_checks=False for performance since we run many models
            idata = pm.sample(
                draws=draws,
                tune=tune,
                chains=chains,
                cores=cores,
                random_seed=seed,
                target_accept=target_accept,
                progressbar=False,
                compute_convergence_checks=False
            )

        # Extract parameter posterior samples and summaries, mapping back to display names
        param_names = {
            'Intercept': 'Intercept',
            'b_A':  f'b_{var_a}',
            'b_B':  f'b_{var_b}',
            'b_AB': f'b_{var_axb}',
            'sigma': 'sigma'
        }

        results = {}
        for var_name, display_name in param_names.items():
            samples = idata.posterior[var_name].values.flatten()
            results[display_name] = {
                'Estimate':  float(np.mean(samples)),
                'Est.Error': float(np.std(samples, ddof=1)),
                'Q2.5':      float(np.percentile(samples, 2.5)),
                'Q97.5':     float(np.percentile(samples, 97.5))
            }

        return {
            "status": "SUCCESS",
            "parameters": results,
            "n": n_obs
        }

    except Exception as e:
        return {
            "status": "FAILED",
            "error_message": f"Bayesian fitting error: {str(e)}"
        }


from concurrent.futures import ProcessPoolExecutor, as_completed

def _fit_one_pair(args):
    """
    Worker function to fit a single Bayesian model for one pair.
    Must be top-level and picklable for ProcessPoolExecutor.
    """
    df = args["df"]
    dep_var = args["dep_var"]
    var_a = args["var_a"]
    var_b = args["var_b"]
    var_axb = args["var_axb"]
    ols_res = args["ols_res"]
    bayesian_settings = args["bayesian_settings"].copy()
    prior_config = args["prior_config"]
    base_variables = args["base_variables"]
    seed = args["seed"]
    force_cores_1 = args.get("force_cores_1", False)

    model_name = var_axb

    if ols_res is None or ols_res.get("status") != "SUCCESS":
        return model_name, {
            "status": "FAILED",
            "error_message": "Skipped. Corresponding OLS model did not succeed."
        }

    ols_coefs = ols_res.get("coefficients", {})
    ols_se    = ols_res.get("standard_errors", {})

    try:
        resolved = resolve_priors(
            var_a=var_a,
            var_b=var_b,
            var_axb=var_axb,
            ols_coefs=ols_coefs,
            ols_se=ols_se,
            prior_config=prior_config,
            base_variables=base_variables,
        )
    except (KeyError, ValueError) as exc:
        return model_name, {
            "status": "FAILED",
            "error_message": f"Prior resolution error: {str(exc)}"
        }

    # Audit log
    print(log_resolved_priors(model_name, resolved))

    if force_cores_1 and bayesian_settings.get("cores", 1) > 1:
        print(f"[parallel_fit] Forcing cores=1 for {model_name} in multi-worker mode to avoid oversubscription.")
        bayesian_settings["cores"] = 1

    settings_to_pass = {k: v for k, v in bayesian_settings.items() if k != "prior_variance"}
    settings_to_pass["seed"] = seed

    res = run_bayesian_model(
        df=df,
        dep_var=dep_var,
        var_a=var_a,
        var_b=var_b,
        var_axb=var_axb,
        ols_coefs=ols_coefs,
        prior_mean_a=resolved[var_a].mean,
        prior_sd_a=resolved[var_a].sd,
        prior_mean_b=resolved[var_b].mean,
        prior_sd_b=resolved[var_b].sd,
        prior_mean_axb=resolved[var_axb].mean,
        prior_sd_axb=resolved[var_axb].sd,
        **settings_to_pass
    )

    return model_name, res


def run_all_bayesian_models(df, dep_var, pairs, ols_results, bayesian_settings,
                            prior_config=None, base_variables=None, n_workers=1,
                            progress_callback=None):
    """
    Runs PyMC models for each combination that succeeded in OLS analysis.

    Parameters
    ----------
    prior_config : PriorConfig or None
        Controls prior-variance mode and optional custom priors.
    base_variables : list[str] or None
        All active base (non-interaction) independent variables for the run.
    n_workers : int
        Number of parallel worker processes for model execution across pairs.
        Defaults to 1 (sequential). When > 1, uses ProcessPoolExecutor and
        forces cores=1 within each worker to prevent CPU oversubscription.
    progress_callback : callable or None
        Function taking (completed_count, total, model_name).
    """
    if prior_config is None:
        prior_config = PriorConfig(
            mode="constant",
            constant_variance_value=float(bayesian_settings.get("prior_variance", 1000.0))
        )

    if base_variables is None:
        base_variables = []

    base_seed = bayesian_settings.get("seed", 1234)
    total = len(pairs)
    results = {}

    if n_workers <= 1:
        # Sequential execution
        for idx, (var_a, var_b) in enumerate(pairs):
            var_axb = f"{var_a}_{var_b}"
            model_name = var_axb

            if progress_callback:
                progress_callback(idx + 1, total, model_name)

            ols_res = ols_results.get(model_name)
            needed_cols = [c for c in [dep_var, var_a, var_b, var_axb] if c in df.columns]
            pair_args = {
                "df": df[needed_cols].copy(),
                "dep_var": dep_var,
                "var_a": var_a,
                "var_b": var_b,
                "var_axb": var_axb,
                "ols_res": ols_res,
                "bayesian_settings": bayesian_settings,
                "prior_config": prior_config,
                "base_variables": base_variables,
                "seed": base_seed,  # sequential mode: preserve single reproducible seed
                "force_cores_1": False,
            }
            m_name, res = _fit_one_pair(pair_args)
            results[m_name] = res
    else:
        # Parallel execution across pairs
        tasks = []
        for idx, (var_a, var_b) in enumerate(pairs):
            var_axb = f"{var_a}_{var_b}"
            model_name = var_axb
            ols_res = ols_results.get(model_name)
            needed_cols = [c for c in [dep_var, var_a, var_b, var_axb] if c in df.columns]
            pair_args = {
                "df": df[needed_cols].copy(),
                "dep_var": dep_var,
                "var_a": var_a,
                "var_b": var_b,
                "var_axb": var_axb,
                "ols_res": ols_res,
                "bayesian_settings": bayesian_settings,
                "prior_config": prior_config,
                "base_variables": base_variables,
                "seed": base_seed + idx,
                "force_cores_1": True,
            }
            tasks.append(pair_args)

        completed_count = 0
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            future_to_model = {executor.submit(_fit_one_pair, arg): arg["var_axb"] for arg in tasks}
            for future in as_completed(future_to_model):
                m_name, res = future.result()
                results[m_name] = res
                completed_count += 1
                if progress_callback:
                    progress_callback(completed_count, total, m_name)

    return results
