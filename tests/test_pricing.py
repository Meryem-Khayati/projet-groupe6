"""
tests/test_pricing.py - Tests unitaires de src/pricing.py (Black-Scholes, Grecques, GBM)
Groupe 6 : Delta-Hedging - role Testeur, semaine 2
Lancer depuis la racine du projet :  pytest tests/ -v
"""
import numpy as np
import pytest
from src.pricing import bs_price, greeks, simulate_gbm, payoff

S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.03, 0.20


# ------------------------------------------------------------ Black-Scholes
def test_parite_call_put():
    call = bs_price(S, K, T, r, sigma, "call")
    put = bs_price(S, K, T, r, sigma, "put")
    assert np.isclose(call - put, S - K * np.exp(-r * T))


@pytest.mark.parametrize("strike", [80.0, 100.0, 120.0])
@pytest.mark.parametrize("vol", [0.1, 0.2, 0.4])
def test_parite_call_put_plusieurs_cas(strike, vol):
    call = bs_price(S, strike, T, r, vol, "call")
    put = bs_price(S, strike, T, r, vol, "put")
    assert np.isclose(call - put, S - strike * np.exp(-r * T))


def test_prix_atm_reference():
    # valeur affichee dans le notebook : 9.4134
    assert abs(bs_price(S, K, T, r, sigma, "call") - 9.4134) < 1e-3


def test_bornes_arbitrage_call():
    c = bs_price(S, K, T, r, sigma, "call")
    assert max(S - K * np.exp(-r * T), 0) <= c <= S


def test_prix_positifs():
    assert bs_price(S, K, T, r, sigma, "call") > 0
    assert bs_price(S, K, T, r, sigma, "put") > 0


def test_payoff():
    assert payoff(110.0, 100.0, "call") == 10.0
    assert payoff(90.0, 100.0, "call") == 0.0
    assert payoff(90.0, 100.0, "put") == 10.0
    assert payoff(110.0, 100.0, "put") == 0.0


# ----------------------------------------------------------------- Grecques
def test_delta_finite_difference():
    h = 1e-3
    num = (bs_price(S + h, K, T, r, sigma) - bs_price(S - h, K, T, r, sigma)) / (2 * h)
    assert abs(num - greeks(S, K, T, r, sigma)["delta"]) < 1e-4


def test_delta_put_finite_difference():
    h = 1e-3
    num = (bs_price(S + h, K, T, r, sigma, "put") - bs_price(S - h, K, T, r, sigma, "put")) / (2 * h)
    assert abs(num - greeks(S, K, T, r, sigma, "put")["delta"]) < 1e-4


def test_gamma_finite_difference():
    h = 1e-2
    d_up = greeks(S + h, K, T, r, sigma)["delta"]
    d_dn = greeks(S - h, K, T, r, sigma)["delta"]
    assert abs((d_up - d_dn) / (2 * h) - greeks(S, K, T, r, sigma)["gamma"]) < 1e-5


def test_vega_finite_difference():
    h = 1e-4
    num = (bs_price(S, K, T, r, sigma + h) - bs_price(S, K, T, r, sigma - h)) / (2 * h)
    assert abs(num - greeks(S, K, T, r, sigma)["vega"]) < 1e-3


def test_delta_bornes():
    for s in [60, 80, 100, 120, 150]:
        dc = greeks(s, K, T, r, sigma, "call")["delta"]
        dp = greeks(s, K, T, r, sigma, "put")["delta"]
        assert 0.0 <= dc <= 1.0
        assert -1.0 <= dp <= 0.0


def test_delta_call_moins_delta_put_vaut_un():
    dc = greeks(S, K, T, r, sigma, "call")["delta"]
    dp = greeks(S, K, T, r, sigma, "put")["delta"]
    assert np.isclose(dc - dp, 1.0)


def test_delta_limites_profondement_itm_otm():
    assert greeks(300.0, K, T, r, sigma)["delta"] > 0.99
    assert greeks(20.0, K, T, r, sigma)["delta"] < 0.01


def test_signes_grecques():
    g = greeks(S, K, T, r, sigma, "call")
    assert g["gamma"] > 0
    assert g["vega"] > 0
    assert g["theta"] < 0      # call ATM : theta negatif
    assert g["rho"] > 0


def test_gamma_identique_call_put():
    gc = greeks(S, K, T, r, sigma, "call")["gamma"]
    gp = greeks(S, K, T, r, sigma, "put")["gamma"]
    assert np.isclose(gc, gp)


def test_relation_fondamentale_bs():
    # Theta + r S Delta + 1/2 sigma^2 S^2 Gamma = r V
    g = greeks(S, K, T, r, sigma, "call")
    lhs = g["theta"] + r * S * g["delta"] + 0.5 * sigma**2 * S**2 * g["gamma"]
    rhs = r * bs_price(S, K, T, r, sigma, "call")
    assert np.isclose(lhs, rhs, atol=1e-8)


# ---------------------------------------------------------------------- GBM
def test_gbm_shape_and_start():
    paths = simulate_gbm(S, 0.05, sigma, T, n=252, n_paths=50)
    assert paths.shape == (50, 253)
    assert np.allclose(paths[:, 0], S)


def test_gbm_prix_positifs():
    paths = simulate_gbm(S, 0.05, sigma, T, n=252, n_paths=200)
    assert np.all(paths > 0)


def test_gbm_une_trajectoire_shape():
    assert simulate_gbm(S, 0.05, sigma, T, n=252, n_paths=1).shape == (1, 253)


def test_gbm_reproductible_avec_seed():
    a = simulate_gbm(S, 0.05, sigma, T, n=50, n_paths=10, seed=7)
    b = simulate_gbm(S, 0.05, sigma, T, n=50, n_paths=10, seed=7)
    c = simulate_gbm(S, 0.05, sigma, T, n=50, n_paths=10, seed=8)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_gbm_moyenne_terminale():
    # E[S_T] = S0 * exp(mu T)  (ecart-type de S_T ~ 21, SE ~ 0.15 avec 20 000 trajectoires)
    mu = 0.05
    paths = simulate_gbm(S, mu, sigma, T, n=50, n_paths=20000, seed=123)
    assert abs(paths[:, -1].mean() - S * np.exp(mu * T)) < 1.0


def test_gbm_volatilite_des_log_rendements():
    paths = simulate_gbm(S, 0.05, sigma, T, n=252, n_paths=500, seed=5)
    lr = np.diff(np.log(paths), axis=1)
    vol_ann = lr.std() * np.sqrt(252)
    assert abs(vol_ann - sigma) < 0.01




# ------------------------------------------------- Grecques : theta et rho
def test_theta_finite_difference():
    h = 1e-4
    num = -(bs_price(S, K, T + h, r, sigma) - bs_price(S, K, T - h, r, sigma)) / (2 * h)
    assert abs(num - greeks(S, K, T, r, sigma)["theta"]) < 1e-3


@pytest.mark.parametrize("kind", ["call", "put"])
def test_rho_finite_difference(kind):
    h = 1e-5
    num = (bs_price(S, K, T, r + h, sigma, kind) - bs_price(S, K, T, r - h, sigma, kind)) / (2 * h)
    assert abs(num - greeks(S, K, T, r, sigma, kind)["rho"]) < 1e-3


def test_relation_fondamentale_bs_put():
    g = greeks(S, K, T, r, sigma, "put")
    lhs = g["theta"] + r * S * g["delta"] + 0.5 * sigma**2 * S**2 * g["gamma"]
    assert np.isclose(lhs, r * bs_price(S, K, T, r, sigma, "put"), atol=1e-8)


# ------------------------------------------------- Comportement pres de l'echeance
def test_prix_tend_vers_payoff_a_echeance():
    eps = 1e-6
    assert abs(bs_price(120.0, 100.0, eps, r, sigma, "call") - 20.0) < 1e-3
    assert abs(bs_price(80.0, 100.0, eps, r, sigma, "call") - 0.0) < 1e-3


def test_delta_tend_vers_limites_a_echeance():
    eps = 1e-6
    assert greeks(120.0, 100.0, eps, r, sigma, "call")["delta"] > 0.99
    assert greeks(80.0, 100.0, eps, r, sigma, "call")["delta"] < 0.01