"""
tests/test_integration_s5.py - Chaîne IA -> fréquence -> simulation 30 jours
Groupe 6 : Delta-Hedging - rôle Ingénieur IA / Testeur
"""
import numpy as np
import pytest

from src import ml
from src.hedging import choisir_frequence, simulation_30_jours

PARAMS = dict(S0=100, K=100, r=0.03, sigma_pricing=0.25, sigma_reelle=0.25, n_paths=500)


@pytest.fixture(scope="module")
def aapl():
    return ml.load_aapl("data/aapl.csv")


@pytest.fixture(scope="module")
def modele(aapl):
    data = ml.build_features(aapl["Close"], aapl["Volume"], aapl["High"], aapl["Low"])
    X_tr, _, y_tr, _ = ml.split_chronologique(data)
    return ml.train_random_forest(X_tr, y_tr, n_estimators=20)


def test_chaine_ia_vers_simulation(aapl, modele):
    vol = ml.predire_volatilite(modele, aapl)
    every = choisir_frequence(vol)
    res = simulation_30_jours(**PARAMS, every=every)
    assert every in (1, 5)
    assert res["n_steps"] == 30
    assert len(res["pnl"]) == PARAMS["n_paths"]
    assert np.isfinite([res["mean_pnl"], res["std_pnl"], res["pnl_q05"]]).all()


def test_volatilite_elevee_augmente_la_frequence():
    assert choisir_frequence(0.40) == 1
    assert choisir_frequence(0.10) == 5


def test_meme_graine_memes_resultats():
    a = simulation_30_jours(**PARAMS, seed=7)
    b = simulation_30_jours(**PARAMS, seed=7)
    np.testing.assert_allclose(a["pnl"], b["pnl"])


def test_couverture_quotidienne_reduit_la_dispersion():
    jour = simulation_30_jours(**PARAMS, every=1)
    semaine = simulation_30_jours(**PARAMS, every=5)
    assert jour["n_rebalances"] > semaine["n_rebalances"]
    assert jour["std_pnl"] < semaine["std_pnl"]


@pytest.mark.parametrize("champ", ["sigma_pricing", "sigma_reelle", "S0", "K"])
def test_valeurs_negatives_refusees(champ):
    with pytest.raises(ValueError):
        simulation_30_jours(**{**PARAMS, champ: -1})