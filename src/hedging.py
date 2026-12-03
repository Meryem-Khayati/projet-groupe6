
"""
hedging.py - Fonctions reutilisables de simulation Delta-Hedging.

Projet 6 : Delta-Hedging & Gestion du Risque
Role : Quant / Data
"""

import numpy as np

from src.pricing import (
    bs_price,
    greeks,
    simulate_gbm,
    delta_hedge_paths,
)


def run_hedging_simulation(
    S0,
    K,
    T,
    r,
    sigma_pricing,
    sigma_reelle,
    n=252,
    n_paths=1000,
    seed=42,
    mu=0.05,
    kind="call",
    every=1,
):
    """
    Execute une simulation complete de Delta-Hedging.

    Parametres
    ----------
    S0 : float
        Prix initial du sous-jacent.
    K : float
        Prix d'exercice de l'option.
    T : float
        Maturite en annees.
    r : float
        Taux sans risque annuel.
    sigma_pricing : float
        Volatilite utilisee pour calculer la prime et le Delta.
    sigma_reelle : float
        Volatilite utilisee pour simuler le marche.
    n : int
        Nombre de pas de simulation.
    n_paths : int
        Nombre de trajectoires simulees.
    seed : int
        Graine aleatoire pour la reproductibilite.
    mu : float
        Drift annuel utilise dans la simulation GBM.
    kind : str
        Type d'option : "call" ou "put".
    every : int
        Frequence de rebalancement :
        1 = quotidien, 5 = hebdomadaire, 21 = mensuel.

    Retour
    ------
    dict
        Parametres, indicateurs financiers et P&L individuels.
    """

    # Verification des parametres
    if S0 <= 0 or K <= 0:
        raise ValueError("S0 et K doivent etre strictement positifs.")

    if T <= 0:
        raise ValueError("La maturite T doit etre strictement positive.")

    if sigma_pricing <= 0 or sigma_reelle <= 0:
        raise ValueError("Les volatilites doivent etre strictement positives.")

    if not isinstance(n, (int, np.integer)) or n <= 0:
        raise ValueError("n doit etre un entier strictement positif.")

    if not isinstance(n_paths, (int, np.integer)) or n_paths <= 0:
        raise ValueError("n_paths doit etre un entier strictement positif.")

    if not isinstance(every, (int, np.integer)) or every <= 0:
        raise ValueError("every doit etre un entier strictement positif.")

    if kind not in ("call", "put"):
        raise ValueError("kind doit etre 'call' ou 'put'.")

    # 1. Calcul de la prime Black-Scholes
    premium = float(
        bs_price(S0, K, T, r, sigma_pricing, kind)
    )

    # 2. Calcul du Delta initial
    initial_delta = float(
        greeks(S0, K, T, r, sigma_pricing, kind)["delta"]
    )

    # 3. Simulation des trajectoires du sous-jacent
    paths = simulate_gbm(
        S0=S0,
        mu=mu,
        sigma=sigma_reelle,
        T=T,
        n=n,
        n_paths=n_paths,
        seed=seed,
    )

    # 4. Calcul du P&L final pour chaque trajectoire
    pnl = delta_hedge_paths(
        paths,
        K,
        T,
        r,
        sigma_pricing,
        kind=kind,
        every=every,
    )

    # 5. Calcul des indicateurs de risque
    mean_pnl = float(np.mean(pnl))
    std_pnl = float(np.std(pnl))
    pnl_q05 = float(np.quantile(pnl, 0.05))

    # Nombre de rebalancements effectues avant maturite
    n_rebalances = len(range(every, n, every))

    return {
        "premium": premium,
        "initial_delta": initial_delta,
        "mean_pnl": mean_pnl,
        "std_pnl": std_pnl,
        "pnl_q05": pnl_q05,
        "n_rebalances": n_rebalances,
        "n_paths": n_paths,
        "n_steps": n,
        "every": every,
        "sigma_pricing": sigma_pricing,
        "sigma_reelle": sigma_reelle,
        "seed": seed,
        "pnl": pnl,
    }
