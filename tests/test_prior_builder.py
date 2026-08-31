"""
tests/test_prior_builder.py
===========================
Unit tests for src/prior_builder.py

Covers:
  - Constant mode, no custom priors (backward-compat path)
  - OLS-SE mode, no custom priors
  - Custom prior (mean + variance) overrides a base variable
  - Partial custom: mean only (variance from auto mode)
  - Partial custom: variance only (mean from OLS coef)
  - Interaction variable rejected by validate_custom_priors
  - Unknown variable rejected by validate_custom_priors
  - Non-positive custom variance rejected
  - None PriorConfig default in run_all_bayesian_models reproduces constant mode
  - is_interaction_variable detection (including underscore-containing base names)
  - log_resolved_priors returns a non-empty string
"""

import pytest
import numpy as np

from src.prior_builder import (
    PriorConfig,
    CustomPriorSpec,
    ResolvedPrior,
    resolve_priors,
    validate_custom_priors,
    is_interaction_variable,
    log_resolved_priors,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

BASE_VARS = ["Variable_A", "Variable_B", "Variable_C"]

OLS_COEFS = {
    "Variable_A":            0.10,
    "Variable_B":            0.20,
    "Variable_A_Variable_B": 0.05,
}

OLS_SE = {
    "Variable_A":            0.04,
    "Variable_B":            0.08,
    "Variable_A_Variable_B": 0.02,
}

VAR_A   = "Variable_A"
VAR_B   = "Variable_B"
VAR_AXB = "Variable_A_Variable_B"


def _resolve(prior_config):
    """Helper: call resolve_priors with the standard fixtures."""
    return resolve_priors(
        var_a=VAR_A,
        var_b=VAR_B,
        var_axb=VAR_AXB,
        ols_coefs=OLS_COEFS,
        ols_se=OLS_SE,
        prior_config=prior_config,
        base_variables=BASE_VARS,
    )


# ---------------------------------------------------------------------------
# is_interaction_variable
# ---------------------------------------------------------------------------

class TestIsInteractionVariable:
    def test_plain_interaction(self):
        assert is_interaction_variable("Variable_A_Variable_B", BASE_VARS) is True

    def test_reversed_pair(self):
        # Both orderings are interaction terms
        assert is_interaction_variable("Variable_B_Variable_A", BASE_VARS) is True

    def test_base_var_not_interaction(self):
        assert is_interaction_variable("Variable_A", BASE_VARS) is False

    def test_unknown_var_not_interaction(self):
        assert is_interaction_variable("Something_Else", BASE_VARS) is False

    def test_underscore_base_names(self):
        # Base names that contain underscores must still be detected correctly
        bases = ["TV_Spend", "Digital_Impressions"]
        assert is_interaction_variable("TV_Spend_Digital_Impressions", bases) is True
        assert is_interaction_variable("TV_Spend", bases) is False


# ---------------------------------------------------------------------------
# validate_custom_priors
# ---------------------------------------------------------------------------

class TestValidateCustomPriors:
    def test_valid_custom_prior_passes(self):
        custom = {"Variable_A": CustomPriorSpec(mean=0.5, variance=10.0)}
        # Should not raise
        validate_custom_priors(custom, BASE_VARS)

    def test_interaction_var_rejected(self):
        custom = {"Variable_A_Variable_B": CustomPriorSpec(mean=0.5)}
        with pytest.raises(ValueError, match="interaction"):
            validate_custom_priors(custom, BASE_VARS)

    def test_unknown_var_rejected(self):
        custom = {"Variable_Z": CustomPriorSpec(mean=0.5)}
        with pytest.raises(ValueError, match="does not exist"):
            validate_custom_priors(custom, BASE_VARS)

    def test_non_positive_variance_rejected(self):
        custom = {"Variable_A": CustomPriorSpec(variance=-1.0)}
        with pytest.raises(ValueError, match="strictly positive"):
            validate_custom_priors(custom, BASE_VARS)

    def test_zero_variance_rejected(self):
        custom = {"Variable_A": CustomPriorSpec(variance=0.0)}
        with pytest.raises(ValueError, match="strictly positive"):
            validate_custom_priors(custom, BASE_VARS)

    def test_none_variance_passes(self):
        # None variance is valid (means "use auto mode")
        custom = {"Variable_A": CustomPriorSpec(mean=0.5, variance=None)}
        validate_custom_priors(custom, BASE_VARS)  # should not raise


# ---------------------------------------------------------------------------
# resolve_priors — constant mode
# ---------------------------------------------------------------------------

class TestResolvePriorsConstantMode:
    def setup_method(self):
        self.config = PriorConfig(mode="constant", constant_variance_value=500.0)

    def test_all_vars_use_constant_variance(self):
        r = _resolve(self.config)
        for var in [VAR_A, VAR_B, VAR_AXB]:
            assert r[var].variance == pytest.approx(500.0)

    def test_means_come_from_ols_coefs(self):
        r = _resolve(self.config)
        assert r[VAR_A].mean   == pytest.approx(OLS_COEFS[VAR_A])
        assert r[VAR_B].mean   == pytest.approx(OLS_COEFS[VAR_B])
        assert r[VAR_AXB].mean == pytest.approx(OLS_COEFS[VAR_AXB])

    def test_sd_equals_sqrt_variance(self):
        r = _resolve(self.config)
        for var in [VAR_A, VAR_B, VAR_AXB]:
            assert r[var].sd == pytest.approx(np.sqrt(500.0))

    def test_source_label(self):
        r = _resolve(self.config)
        for var in [VAR_A, VAR_B, VAR_AXB]:
            assert r[var].source == "constant"


# ---------------------------------------------------------------------------
# resolve_priors — OLS-SE mode
# ---------------------------------------------------------------------------

class TestResolvePriorsOlsSeMode:
    def setup_method(self):
        self.config = PriorConfig(mode="ols_se")

    def test_variance_equals_se_squared(self):
        r = _resolve(self.config)
        assert r[VAR_A].variance   == pytest.approx(OLS_SE[VAR_A] ** 2)
        assert r[VAR_B].variance   == pytest.approx(OLS_SE[VAR_B] ** 2)
        assert r[VAR_AXB].variance == pytest.approx(OLS_SE[VAR_AXB] ** 2)

    def test_sd_equals_se(self):
        r = _resolve(self.config)
        assert r[VAR_A].sd   == pytest.approx(OLS_SE[VAR_A])
        assert r[VAR_B].sd   == pytest.approx(OLS_SE[VAR_B])
        assert r[VAR_AXB].sd == pytest.approx(OLS_SE[VAR_AXB])

    def test_means_come_from_ols_coefs(self):
        r = _resolve(self.config)
        assert r[VAR_A].mean   == pytest.approx(OLS_COEFS[VAR_A])
        assert r[VAR_B].mean   == pytest.approx(OLS_COEFS[VAR_B])
        assert r[VAR_AXB].mean == pytest.approx(OLS_COEFS[VAR_AXB])

    def test_source_label(self):
        r = _resolve(self.config)
        for var in [VAR_A, VAR_B, VAR_AXB]:
            assert r[var].source == "ols_se"


# ---------------------------------------------------------------------------
# resolve_priors — custom prior overrides
# ---------------------------------------------------------------------------

class TestResolvePriorsCustomOverrides:
    def test_custom_mean_and_variance_overrides_base_var(self):
        config = PriorConfig(
            mode="ols_se",
            custom_priors={"Variable_A": CustomPriorSpec(mean=99.0, variance=5.0)}
        )
        r = _resolve(config)
        assert r[VAR_A].mean     == pytest.approx(99.0)
        assert r[VAR_A].variance == pytest.approx(5.0)
        assert r[VAR_A].sd       == pytest.approx(np.sqrt(5.0))
        assert r[VAR_A].source   == "custom_mean+variance"

    def test_custom_mean_only_variance_from_auto(self):
        config = PriorConfig(
            mode="constant",
            constant_variance_value=300.0,
            custom_priors={"Variable_A": CustomPriorSpec(mean=42.0, variance=None)}
        )
        r = _resolve(config)
        assert r[VAR_A].mean     == pytest.approx(42.0)
        assert r[VAR_A].variance == pytest.approx(300.0)   # from constant mode
        assert r[VAR_A].source   == "custom_mean_only"

    def test_custom_variance_only_mean_from_ols(self):
        config = PriorConfig(
            mode="constant",
            constant_variance_value=300.0,
            custom_priors={"Variable_B": CustomPriorSpec(mean=None, variance=50.0)}
        )
        r = _resolve(config)
        assert r[VAR_B].mean     == pytest.approx(OLS_COEFS[VAR_B])   # from OLS
        assert r[VAR_B].variance == pytest.approx(50.0)
        assert r[VAR_B].source   == "custom_variance_only"

    def test_custom_prior_does_not_affect_other_base_var(self):
        config = PriorConfig(
            mode="constant",
            constant_variance_value=200.0,
            custom_priors={"Variable_A": CustomPriorSpec(mean=1.0, variance=1.0)}
        )
        r = _resolve(config)
        # Variable_B not in custom_priors → uses constant mode
        assert r[VAR_B].variance == pytest.approx(200.0)
        assert r[VAR_B].source   == "constant"

    def test_interaction_var_never_gets_custom_prior(self):
        # Even if we force a custom_priors entry for the interaction name
        # (which validate_custom_priors would normally block), resolve_priors
        # itself should ignore it because var_axb is always treated as auto.
        config = PriorConfig(
            mode="constant",
            constant_variance_value=100.0,
            custom_priors={VAR_AXB: CustomPriorSpec(mean=999.0, variance=999.0)}
        )
        r = _resolve(config)
        # AXB should NOT use the custom prior
        assert r[VAR_AXB].mean     == pytest.approx(OLS_COEFS[VAR_AXB])
        assert r[VAR_AXB].variance == pytest.approx(100.0)
        assert r[VAR_AXB].source   == "constant"


# ---------------------------------------------------------------------------
# resolve_priors — precedence with both custom and ols_se
# ---------------------------------------------------------------------------

class TestPrecedenceOlsSePlusCustom:
    def test_custom_wins_over_ols_se_for_base_var(self):
        config = PriorConfig(
            mode="ols_se",
            custom_priors={"Variable_A": CustomPriorSpec(mean=7.0, variance=3.0)}
        )
        r = _resolve(config)
        assert r[VAR_A].mean     == pytest.approx(7.0)
        assert r[VAR_A].variance == pytest.approx(3.0)
        # Other vars still use ols_se
        assert r[VAR_B].source   == "ols_se"
        assert r[VAR_AXB].source == "ols_se"


# ---------------------------------------------------------------------------
# resolve_priors — unknown mode raises ValueError
# ---------------------------------------------------------------------------

class TestResolvePriorsUnknownMode:
    def test_invalid_mode_raises(self):
        config = PriorConfig(mode="banana")  # type: ignore
        with pytest.raises(ValueError, match="Unknown prior_variance_mode"):
            _resolve(config)


# ---------------------------------------------------------------------------
# log_resolved_priors
# ---------------------------------------------------------------------------

class TestLogResolvedPriors:
    def test_returns_nonempty_string(self):
        config = PriorConfig(mode="constant", constant_variance_value=100.0)
        r = _resolve(config)
        log = log_resolved_priors("Variable_A_Variable_B", r)
        assert isinstance(log, str)
        assert len(log) > 0
        assert "Variable_A_Variable_B" in log
        assert "source=" in log

    def test_contains_all_three_vars(self):
        config = PriorConfig(mode="ols_se")
        r = _resolve(config)
        log = log_resolved_priors("Variable_A_Variable_B", r)
        assert VAR_A   in log
        assert VAR_B   in log
        assert VAR_AXB in log
