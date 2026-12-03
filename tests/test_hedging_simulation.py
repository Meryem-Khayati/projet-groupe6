
import numpy as np
import pytest

from src.hedging import run_hedging_simulation


# Paramètres communs aux tests
PARAMS = {
    "S0": 100,
    "K": 100,
    "T": 1,
    "r": 0.03,
    "sigma_pricing": 0.20,
    "sigma_reelle": 0.20,
    "n": 252,
    "n_paths": 1000,
    "seed": 42,
}


def test_simulation_returns_expected_results():
    """Vérifie les résultats et les clés retournés par la simulation."""

    result = run_hedging_simulation(**PARAMS)

    expected_keys = {
        "premium",
        "initial_delta",
        "mean_pnl",
        "std_pnl",
        "pnl_q05",
        "n_rebalances",
        "n_paths",
        "n_steps",
        "every",
        "sigma_pricing",
        "sigma_reelle",
        "seed",
        "pnl",
    }

    assert expected_keys.issubset(result.keys())
    assert len(result["pnl"]) == PARAMS["n_paths"]
    assert np.all(np.isfinite(result["pnl"]))


def test_simulation_statistics_are_correct():
    """Vérifie que les indicateurs correspondent aux P&L individuels."""

    result = run_hedging_simulation(**PARAMS)
    pnl = result["pnl"]

    assert np.isclose(result["mean_pnl"], np.mean(pnl))
    assert np.isclose(result["std_pnl"], np.std(pnl))
    assert np.isclose(result["pnl_q05"], np.quantile(pnl, 0.05))


def test_simulation_is_reproducible():
    """Deux simulations avec la même seed doivent donner les mêmes résultats."""

    result1 = run_hedging_simulation(**PARAMS)
    result2 = run_hedging_simulation(**PARAMS)

    assert np.allclose(result1["pnl"], result2["pnl"])
    assert result1["premium"] == result2["premium"]
    assert result1["initial_delta"] == result2["initial_delta"]


def test_daily_rebalancing_count():
    """Vérifie le nombre de rebalancements quotidiens."""

    result = run_hedging_simulation(**PARAMS, every=1)

    assert result["n_rebalances"] == 251


def test_weekly_rebalancing_count():
    """Vérifie le nombre de rebalancements hebdomadaires."""

    result = run_hedging_simulation(**PARAMS, every=5)

    assert result["n_rebalances"] == 50


def test_monthly_rebalancing_count():
    """Vérifie le nombre de rebalancements mensuels."""

    result = run_hedging_simulation(**PARAMS, every=21)

    assert result["n_rebalances"] == 11


def test_invalid_initial_price():
    """S0 doit être strictement positif."""

    with pytest.raises(ValueError):
        run_hedging_simulation(**{**PARAMS, "S0": -100})


def test_invalid_maturity():
    """T doit être strictement positif."""

    with pytest.raises(ValueError):
        run_hedging_simulation(**{**PARAMS, "T": 0})


def test_invalid_volatility():
    """Les volatilités doivent être strictement positives."""

    with pytest.raises(ValueError):
        run_hedging_simulation(**{**PARAMS, "sigma_reelle": 0})


def test_invalid_option_kind():
    """Le type d'option doit être call ou put."""

    with pytest.raises(ValueError):
        run_hedging_simulation(**PARAMS, kind="invalid")


def test_invalid_rebalancing_frequency():
    """La fréquence de rebalancement doit être un entier positif."""

    with pytest.raises(ValueError):
        run_hedging_simulation(**PARAMS, every=0)
