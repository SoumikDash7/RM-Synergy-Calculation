"""
src/prior_builder.py
====================
Resolves Bayesian prior (mean, variance) for each regression variable in a
single model, given:

  - the OLS result for that model (provides coefficient means and standard errors)
  - the global prior-variance mode  ("constant" | "ols_se")
  - an optional dict of user-supplied custom priors keyed by base-variable name

Precedence (per variable):
  1. Custom prior supplied by user (base variables only — interaction vars are ineligible)
  2. Automatic mode:
       "constant" → single constant_variance_value for all auto-mode variables
       "ols_se"   → variance = OLS_SE²  (so prior_sd = OLS_SE) per variable

This module is inserted between the OLS stage and the Bayesian stage.
It does NOT touch ols_analysis.py or the PyMC sampling code in bayesian_analysis.py.

OLS-SE variance transformation note
-------------------------------------
When mode == "ols_se":
    prior_variance  = se ** 2
    prior_sd        = se          (because sqrt(se²) = se)

This encodes ±1 OLS-SE of prior uncertainty per variable, which is the natural
"data-informed" interpretation. Using se directly as variance would instead give
prior_sd = sqrt(se), which is harder to interpret and typically too wide.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Literal, Optional


# ---------------------------------------------------------------------------
# Type alias
# ---------------------------------------------------------------------------

PriorVarianceMode = Literal["constant", "ols_se"]


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class CustomPriorSpec:
    """
    Optional user-supplied prior for a single base variable.
    Either field may be None; None means "fall back to automatic mode for
    that field".

    Attributes
    ----------
    mean     : float or None
        Overrides the OLS coefficient as the prior mean.
        If None, the OLS coefficient is used as the mean.
    variance : float or None
        Overrides the auto-mode variance as the prior variance.
        Must be strictly positive if provided.
        If None, the auto-mode (constant or ols_se) determines the variance.
    """
    mean: Optional[float] = None
    variance: Optional[float] = None


@dataclass
class ResolvedPrior:
    """
    Fully resolved prior for a single regression variable — ready to pass
    into the Bayesian sampling stage as PyMC Normal distribution parameters.

    Attributes
    ----------
    mean     : float   — prior mean (mu)
    variance : float   — prior variance
    sd       : float   — prior standard deviation = sqrt(variance)
    source   : str     — audit label, one of:
                         "custom_mean+variance"   both mean and variance are user-specified
                         "custom_mean_only"        mean is user-specified; variance is from auto mode
                         "custom_variance_only"    mean is from OLS; variance is user-specified
                         "constant"                both from constant-variance mode
                         "ols_se"                  both from OLS-SE mode (variance = se²)
    """
    mean: float
    variance: float
    sd: float
    source: str


@dataclass
class PriorConfig:
    """
    Top-level prior configuration object.

    Created from user-facing settings (Streamlit UI or function parameters)
    and passed unchanged through the pipeline to run_all_bayesian_models().

    Attributes
    ----------
    mode : "constant" | "ols_se"
        Automatic prior-variance mode for variables without a custom prior.
        "constant" — existing behaviour, preserved as-is.
        "ols_se"   — new mode: variance = OLS_SE² per variable.

    constant_variance_value : float
        Used only when mode == "constant".
        Equivalent to the existing `prior_variance` parameter.
        Default: 1000.0  (matches the existing app default).

    custom_priors : dict[str, CustomPriorSpec]
        Optional user-supplied priors keyed by BASE variable name.
        Interaction variables (e.g. "Var_A_Var_B") must never appear as keys;
        validate_custom_priors() will reject them with a clear error.
        Default: empty dict (no custom priors → full automatic mode).
    """
    mode: PriorVarianceMode = "constant"
    constant_variance_value: float = 1000.0
    custom_priors: dict[str, CustomPriorSpec] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Interaction-variable detection
# ---------------------------------------------------------------------------

def is_interaction_variable(var_name: str, base_variables: list[str]) -> bool:
    """
    Returns True if *var_name* is a derived/interaction term.

    Detection rule
    --------------
    A variable is an interaction term if it equals "{base_a}_{base_b}"
    for some (base_a, base_b) pair drawn from *base_variables*, where
    base_a ≠ base_b.

    This correctly handles base variable names that themselves contain
    underscores (e.g. "TV_Spend"), because we enumerate all combinations
    from the known base list rather than splitting the string blindly.

    Parameters
    ----------
    var_name       : name to test
    base_variables : list of ALL active independent (base) variables in the run
    """
    for base_a in base_variables:
        for base_b in base_variables:
            if base_a != base_b and var_name == f"{base_a}_{base_b}":
                return True
    return False


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_custom_priors(
    custom_priors: dict[str, CustomPriorSpec],
    base_variables: list[str],
) -> None:
    """
    Validates all keys and values in *custom_priors*.

    Raises ValueError (with a human-readable message) if any entry:
      - refers to a variable that is NOT in base_variables (unknown variable)
      - refers to a variable that IS an interaction/derived term
      - specifies a non-positive variance

    Parameters
    ----------
    custom_priors  : dict of {var_name: CustomPriorSpec} to validate
    base_variables : list of base (non-interaction) independent variables
    """
    for var_name, spec in custom_priors.items():
        # Check: is this an interaction variable?
        if is_interaction_variable(var_name, base_variables):
            raise ValueError(
                f"Custom prior rejected for '{var_name}': this appears to be an "
                f"interaction/derived variable (matches the pattern base_a_base_b). "
                f"Custom priors may only be applied to base variables. "
                f"Interaction variables always use the automatic prior-variance mode."
            )

        # Check: does the variable exist in the model at all?
        if var_name not in base_variables:
            raise ValueError(
                f"Custom prior rejected for '{var_name}': this variable does not "
                f"exist in the model's independent variable list. "
                f"Valid base variables: {sorted(base_variables)}"
            )

        # Check: variance must be strictly positive if supplied
        if spec.variance is not None and spec.variance <= 0.0:
            raise ValueError(
                f"Custom prior variance for '{var_name}' must be strictly positive "
                f"(got {spec.variance})."
            )


# ---------------------------------------------------------------------------
# Core resolver
# ---------------------------------------------------------------------------

def resolve_priors(
    var_a: str,
    var_b: str,
    var_axb: str,
    ols_coefs: dict[str, float],
    ols_se: dict[str, float],
    prior_config: PriorConfig,
    base_variables: list[str],
) -> dict[str, ResolvedPrior]:
    """
    Resolves the Bayesian prior (mean, variance, sd, source) for each of the
    three regression variables in one model: var_a, var_b, and var_axb.

    Precedence per variable
    -----------------------
    1. User-supplied custom prior (base variables only; var_axb is always skipped).
    2. Automatic mode selected for the run:
         "constant" → variance = prior_config.constant_variance_value
         "ols_se"   → variance = ols_se[var] ** 2  (prior_sd = ols_se[var])

    Parameters
    ----------
    var_a, var_b    : base variable names for this specific model
    var_axb         : interaction column name (= f"{var_a}_{var_b}")
    ols_coefs       : OLS coefficients dict  from ols_result["coefficients"]
    ols_se          : OLS standard errors dict from ols_result["standard_errors"]
    prior_config    : PriorConfig instance carrying mode + custom_priors
    base_variables  : list of ALL base independent variables in the run
                      (used to verify custom-prior eligibility)

    Returns
    -------
    dict mapping each of {var_a, var_b, var_axb} to a ResolvedPrior.

    Raises
    ------
    ValueError  if prior_config.mode is not a recognised PriorVarianceMode.
    KeyError    if a required key is missing from ols_coefs or ols_se.
    """
    resolved: dict[str, ResolvedPrior] = {}

    for var in [var_a, var_b, var_axb]:
        ols_mean = float(ols_coefs[var])    # OLS coefficient = default prior mean

        # var_axb is never eligible for a custom prior
        custom: Optional[CustomPriorSpec] = None
        if var != var_axb:
            custom = prior_config.custom_priors.get(var)

        # ── Resolve mean ────────────────────────────────────────────────────
        if custom is not None and custom.mean is not None:
            prior_mean = float(custom.mean)
            has_custom_mean = True
        else:
            prior_mean = ols_mean
            has_custom_mean = False

        # ── Resolve variance ────────────────────────────────────────────────
        if custom is not None and custom.variance is not None:
            prior_var = float(custom.variance)
            has_custom_var = True
        else:
            has_custom_var = False
            if prior_config.mode == "constant":
                prior_var = float(prior_config.constant_variance_value)
            elif prior_config.mode == "ols_se":
                se = float(ols_se[var])
                # variance = se²  →  prior_sd = se
                # This is the natural "data-informed" interpretation:
                # ±1 OLS-SE of prior uncertainty around the OLS point estimate.
                prior_var = se ** 2
            else:
                raise ValueError(
                    f"Unknown prior_variance_mode: '{prior_config.mode}'. "
                    f"Valid options are 'constant' and 'ols_se'."
                )

        # ── Determine audit source label ────────────────────────────────────
        if has_custom_mean and has_custom_var:
            source = "custom_mean+variance"
        elif has_custom_mean and not has_custom_var:
            source = "custom_mean_only"
        elif not has_custom_mean and has_custom_var:
            source = "custom_variance_only"
        elif prior_config.mode == "constant":
            source = "constant"
        else:  # ols_se, no custom override
            source = "ols_se"

        resolved[var] = ResolvedPrior(
            mean=prior_mean,
            variance=prior_var,
            sd=float(np.sqrt(prior_var)),
            source=source,
        )

    return resolved


# ---------------------------------------------------------------------------
# Audit logger
# ---------------------------------------------------------------------------

def log_resolved_priors(model_name: str, resolved: dict[str, ResolvedPrior]) -> str:
    """
    Returns a human-readable audit string for the resolved priors of one model.

    Intended for printing to the console / Streamlit terminal so the prior
    source for every variable is auditable per run.

    Example output
    --------------
    [prior_builder] Model: Variable_A_Variable_B
      Variable_A                          → mean=    0.0300  sd=    0.0500  variance=  0.002500  source=custom_mean+variance
      Variable_B                          → mean=    0.1234  sd=    0.0312  variance=  0.000974  source=ols_se
      Variable_A_Variable_B               → mean=   -0.0021  sd=    0.0187  variance=  0.000350  source=ols_se
    """
    lines = [f"[prior_builder] Model: {model_name}"]
    for var, rp in resolved.items():
        lines.append(
            f"  {var:<40} -> "
            f"mean={rp.mean:>10.4f}  "
            f"sd={rp.sd:>10.4f}  "
            f"variance={rp.variance:>12.6f}  "
            f"source={rp.source}"
        )
    return "\n".join(lines)
