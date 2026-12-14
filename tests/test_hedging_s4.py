
import numpy as np
import pytest

from src.hedging import (
    simulation_30_jours,
    choisir_frequence,
    delta_hedge_adaptatif,
)

from src.pricing import (
    simulate_gbm,
    delta_hedge_paths,
)


def test_simulation_30_jours():

    result = simulation_30_jours(
        S0=100,
        K=100,
        r=0.03,
        sigma_pricing=0.20,
        sigma_reelle=0.20,
        n_paths=100,
    )

    assert result["n_steps"] == 30
    assert result["n_paths"] == 100
    assert result["n_rebalances"] == 5
    assert np.all(np.isfinite(result["pnl"]))


@pytest.mark.parametrize(
    "vol,expected",
    [(0.15, 5), (0.25, 1), (0.35, 1)],
)
def test_choisir_frequence(vol, expected):

    assert choisir_frequence(vol) == expected


def test_volatilite_invalide():

    with pytest.raises(ValueError):
        choisir_frequence(-0.10)


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize(
    "vol,every,count",
    [(0.10, 5, 5), (0.40, 1, 29)],
)
def test_adaptatif_equivalent_fixe(
    kind, vol, every, count
):

    T = 30 / 252

    S = simulate_gbm(
        S0=100,
        mu=0.05,
        sigma=0.20,
        T=T,
        n=30,
        n_paths=100,
        seed=42,
    )

    result = delta_hedge_adaptatif(
        S=S,
        K=100,
        T=T,
        r=0.03,
        sigma_pricing=0.20,
        volatilites_predites=np.full(30, vol),
        kind=kind,
    )

    fixe = delta_hedge_paths(
        S,
        100,
        T,
        0.03,
        0.20,
        kind=kind,
        every=every,
    )

    assert np.allclose(result["pnl"], fixe)

    assert np.all(
        result["n_rebalances"] == count
    )


def test_adaptatif_volatilite_variable():

    S = simulate_gbm(
        S0=100,
        mu=0.05,
        sigma=0.20,
        T=30 / 252,
        n=30,
        n_paths=100,
        seed=42,
    )

    vols = np.array(
        [0.10] * 15 + [0.40] * 15
    )

    result = delta_hedge_adaptatif(
        S=S,
        K=100,
        T=30 / 252,
        r=0.03,
        sigma_pricing=0.20,
        volatilites_predites=vols,
    )

    assert np.all(np.isfinite(result["pnl"]))

    assert 5 < result["mean_rebalances"] < 29

    assert np.isclose(
        result["mean_pnl"],
        np.mean(result["pnl"]),
    )
