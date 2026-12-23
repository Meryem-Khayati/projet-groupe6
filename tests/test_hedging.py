"""
tests/test_hedging.py - Tests de la couverture delta (src/pricing.py)
Groupe 6 : Delta-Hedging - role Testeur, semaine 2
Lancer depuis la racine du projet :  pytest tests/ -v
"""
import numpy as np
import pytest
from src.pricing import simulate_gbm, delta_hedge, delta_hedge_paths

S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.03, 0.20


@pytest.fixture(scope="module")
def paths_2000():
    # simulees une seule fois pour tous les tests du module
    return simulate_gbm(S, 0.05, sigma, T, n=252, n_paths=2000, seed=42)


# -------------------------------------------------- coherence des deux versions
def test_hedge_single_path_matches_vectorized():
    paths = simulate_gbm(S, 0.05, sigma, T, n=252, n_paths=5, seed=1)
    vect = delta_hedge_paths(paths, K, T, r, sigma)
    for i in range(5):
        assert abs(delta_hedge(paths[i], K, T, r, sigma) - vect[i]) < 1e-8


def test_hedge_put_single_path_matches_vectorized():
    paths = simulate_gbm(S, 0.05, sigma, T, n=252, n_paths=5, seed=2)
    vect = delta_hedge_paths(paths, K, T, r, sigma, kind="put")
    for i in range(5):
        assert abs(delta_hedge(paths[i], K, T, r, sigma, kind="put") - vect[i]) < 1e-8


def test_hedge_output_shape(paths_2000):
    pnl = delta_hedge_paths(paths_2000, K, T, r, sigma)
    assert pnl.shape == (2000,)
    assert np.all(np.isfinite(pnl))


# ------------------------------------------------------- P&L centre autour de 0
def test_hedge_pnl_centered_near_zero(paths_2000):
    pnl = delta_hedge_paths(paths_2000, K, T, r, sigma)
    assert abs(pnl.mean()) < 0.3
    assert pnl.std() < 2.0


def test_hedge_put_pnl_centered_near_zero(paths_2000):
    pnl = delta_hedge_paths(paths_2000, K, T, r, sigma, kind="put")
    assert abs(pnl.mean()) < 0.3
    assert pnl.std() < 2.0


# ----------------------------------------------------- frequence de rebalancement
# def test_more_rebalancing_less_risk(paths_2000):
#     daily = delta_hedge_paths(paths_2000, K, T, r, sigma, every=1).std()
#     monthly = delta_hedge_paths(paths_2000, K, T, r, sigma, every=21).std()
#     assert daily < monthly


def test_ordre_des_frequences(paths_2000):
    s_q = delta_hedge_paths(paths_2000, K, T, r, sigma, every=1).std()
    s_h = delta_hedge_paths(paths_2000, K, T, r, sigma, every=5).std()
    s_m = delta_hedge_paths(paths_2000, K, T, r, sigma, every=21).std()
    assert s_q < s_h < s_m


def test_loi_en_racine_de_n(paths_2000):
    # 252 vs 12 rebalancements : ratio theorique sqrt(21) ~ 4.6 (notebook : 4.59)
    s_q = delta_hedge_paths(paths_2000, K, T, r, sigma, every=1).std()
    s_m = delta_hedge_paths(paths_2000, K, T, r, sigma, every=21).std()
    assert 3.5 < s_m / s_q < 6.0


# ----------------------------------------------------- sigma_reelle != sigma_pricing
def test_gamma_scalping_vol_reelle_superieure():
    # vendeur d'option : si la vol reelle > vol de pricing, il perd en moyenne
    paths = simulate_gbm(S, 0.05, 0.30, T, n=252, n_paths=1000, seed=42)
    pnl = delta_hedge_paths(paths, K, T, r, 0.20)
    assert pnl.mean() < -1.0


def test_gamma_scalping_vol_reelle_inferieure():
    # si la vol reelle < vol de pricing, le vendeur gagne en moyenne
    paths = simulate_gbm(S, 0.05, 0.10, T, n=252, n_paths=1000, seed=42)
    pnl = delta_hedge_paths(paths, K, T, r, 0.20)
    assert pnl.mean() > 1.0


def test_pnl_moyen_monotone_en_sigma_reelle():
    means = []
    for sr in [0.10, 0.20, 0.30]:
        p = simulate_gbm(S, 0.05, sr, T, n=252, n_paths=500, seed=42)
        means.append(delta_hedge_paths(p, K, T, r, 0.20).mean())
    assert means[0] > means[1] > means[2]


# ------------------------------------------------------------------ robustesse
def test_hedge_reproductible_avec_seed():
    a = delta_hedge_paths(simulate_gbm(S, 0.05, sigma, T, 252, 100, seed=9), K, T, r, sigma)
    b = delta_hedge_paths(simulate_gbm(S, 0.05, sigma, T, 252, 100, seed=9), K, T, r, sigma)
    assert np.array_equal(a, b)


def test_hedge_independant_du_drift_en_moyenne():
    # la couverture delta ne depend pas de mu : le P&L moyen reste ~ 0
    for mu in [-0.10, 0.0, 0.20]:
        p = simulate_gbm(S, mu, sigma, T, 252, 1000, seed=3)
        assert abs(delta_hedge_paths(p, K, T, r, sigma).mean()) < 0.4



# ------------------------------------------------- every non diviseur de n
def test_every_non_diviseur_de_n():
    # 252 n'est pas divisible par 5, 7, 100
    p = simulate_gbm(S, 0.05, sigma, T, 252, 5, seed=1)
    for e in (5, 7, 100):
        assert np.all(np.isfinite(delta_hedge_paths(p, K, T, r, sigma, every=e)))


# ------------------------------------------------- ITM / OTM / non-ATM
@pytest.mark.parametrize("K_test", [60.0, 100.0, 140.0])
def test_hedge_strikes_variés(K_test):
    p = simulate_gbm(S, 0.05, sigma, T, 252, 500, seed=11)
    pnl = delta_hedge_paths(p, K_test, T, r, sigma)
    assert np.all(np.isfinite(pnl))
    assert abs(pnl.mean()) < 1.0

    

# ------------------------------------------------- parite call / put
def test_pnl_call_egal_pnl_put(paths_2000):
    call = delta_hedge_paths(paths_2000, K, T, r, sigma, kind="call")
    put = delta_hedge_paths(paths_2000, K, T, r, sigma, kind="put")
    np.testing.assert_allclose(call, put, atol=1e-8)