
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


# ============================================================
# S3 - Simulation generale de Delta-Hedging
# ============================================================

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


# ============================================================
# S4 - Simulation sur 30 jours pour le Wizard Odoo
# ============================================================

def simulation_30_jours(
    S0,
    K,
    r,
    sigma_pricing,
    sigma_reelle,
    n_paths=1000,
    seed=42,
    mu=0.05,
    kind="call",
    every=5,
):
    """
    Simule une couverture Delta-Hedging sur 30 jours de bourse.

    Parametres
    ----------
    S0 : float
        Prix initial du sous-jacent.
    K : float
        Prix d'exercice de l'option.
    r : float
        Taux sans risque annuel.
    sigma_pricing : float
        Volatilite annuelle utilisee pour le pricing.
    sigma_reelle : float
        Volatilite annuelle utilisee pour la simulation.
    n_paths : int
        Nombre de trajectoires simulees.
    seed : int
        Graine aleatoire pour la reproductibilite.
    mu : float
        Drift annuel du sous-jacent.
    kind : str
        Type d'option : "call" ou "put".
    every : int
        Frequence de reequilibrage :
        1 = quotidien, 5 = hebdomadaire.

    Retour
    ------
    dict
        Prime, Delta initial, P&L moyen, ecart-type,
        quantile a 5 % et resultats de la simulation.

    Notes
    -----
    La maturite est fixee a 30/252 annee.
    La simulation comporte exactement 30 pas.
    """

    return run_hedging_simulation(
        S0=S0,
        K=K,
        T=30 / 252,
        r=r,
        sigma_pricing=sigma_pricing,
        sigma_reelle=sigma_reelle,
        n=30,
        n_paths=n_paths,
        seed=seed,
        mu=mu,
        kind=kind,
        every=every,
    )


# ============================================================
# S4 - Choix adaptatif de la frequence de reequilibrage
# ============================================================

def choisir_frequence(volatilite_predite, seuil=0.25):
    """
    Determine la frequence de reequilibrage selon
    la volatilite annualisee predite par l'IA.

    Parametres
    ----------
    volatilite_predite : float
        Estimation de la volatilite annualisee.
        Exemple : 0.30 correspond a 30 %.
    seuil : float
        Seuil de volatilite annualisee.
        Par defaut : 0.25, soit 25 %.

    Retour
    ------
    int
        1 : reequilibrage quotidien si la volatilite
            est superieure ou egale au seuil.

        5 : reequilibrage hebdomadaire si la volatilite
            est inferieure au seuil.
    """

    if not np.isfinite(volatilite_predite):
        raise ValueError("Volatilite non valide.")

    if volatilite_predite < 0:
        raise ValueError(
            "La volatilite doit etre positive ou nulle."
        )

    if not np.isfinite(seuil) or seuil <= 0:
        raise ValueError(
            "Le seuil doit etre strictement positif."
        )

    return 1 if volatilite_predite >= seuil else 5
# ============================================================
# S4 - Moteur de Delta-Hedging adaptatif
# ============================================================

def delta_hedge_adaptatif(
    S,
    K,
    T,
    r,
    sigma_pricing,
    volatilites_predites,
    seuil=0.25,
    kind="call",
):
    """
    Calcule le P&L d'une couverture Delta-Hedging adaptative.

    S : tableau de prix de forme (n_paths, n_steps + 1).
    volatilites_predites : volatilites annualisees disponibles
        a chaque date de decision, sans information future.
    seuil : seuil de passage au reequilibrage quotidien.

    Retourne les P&L et le nombre de reequilibrages
    pour chaque trajectoire.

    La volatilite de pricing reste constante afin de comparer
    uniquement l'effet de la frequence de couverture.
    """

    S = np.asarray(S, dtype=float)
    vols = np.asarray(volatilites_predites, dtype=float)

    if S.ndim != 2 or S.shape[1] < 2 or S.shape[0] == 0:
        raise ValueError("Format des trajectoires invalide.")

    if not np.all(np.isfinite(S)) or np.any(S <= 0):
        raise ValueError("Prix invalides.")

    if not np.all(np.isfinite([K, T, r, sigma_pricing, seuil])):
        raise ValueError("Parametres non finis.")

    if K <= 0 or T <= 0 or sigma_pricing <= 0 or seuil <= 0:
        raise ValueError("Parametres invalides.")

    if kind not in ("call", "put"):
        raise ValueError("Type d'option invalide.")

    n_paths, n_points = S.shape
    n = n_points - 1
    dt = T / n

    if vols.ndim == 1 and len(vols) == n:
        vols = np.broadcast_to(vols, (n_paths, n))

    if vols.shape != (n_paths, n):
        raise ValueError("Format des volatilites invalide.")

    if not np.all(np.isfinite(vols)) or np.any(vols < 0):
        raise ValueError("Volatilites predites invalides.")

    premium = bs_price(
        S[:, 0], K, T, r, sigma_pricing, kind
    )

    delta = greeks(
        S[:, 0], K, T, r, sigma_pricing, kind
    )["delta"]

    cash = premium - delta * S[:, 0]

    last = np.zeros(n_paths, dtype=int)
    counts = np.zeros(n_paths, dtype=int)

    for k in range(1, n):

        cash *= np.exp(r * dt)

        frequences = np.where(
            vols[:, k] >= seuil, 1, 5
        )

        masque = (k - last) >= frequences

        if np.any(masque):

            new_delta = greeks(
                S[masque, k],
                K,
                T - k * dt,
                r,
                sigma_pricing,
                kind,
            )["delta"]

            cash[masque] -= (
                new_delta - delta[masque]
            ) * S[masque, k]

            delta[masque] = new_delta
            last[masque] = k
            counts[masque] += 1

    cash *= np.exp(r * dt)

    if kind == "call":
        payoff_final = np.maximum(S[:, -1] - K, 0)
    else:
        payoff_final = np.maximum(K - S[:, -1], 0)

    pnl = cash + delta * S[:, -1] - payoff_final

    return {
        "pnl": pnl,
        "mean_pnl": float(np.mean(pnl)),
        "std_pnl": float(np.std(pnl)),
        "pnl_q05": float(np.quantile(pnl, 0.05)),
        "n_rebalances": counts,
        "mean_rebalances": float(np.mean(counts)),
    }
# ============================================================
# S4 - Moteur de Delta-Hedging adaptatif
# ============================================================

def delta_hedge_adaptatif(
    S,
    K,
    T,
    r,
    sigma_pricing,
    volatilites_predites,
    seuil=0.25,
    kind="call",
):
    """
    Calcule le P&L d'une couverture Delta-Hedging adaptative.

    S : tableau de prix de forme (n_paths, n_steps + 1).
    volatilites_predites : volatilites annualisees disponibles
        a chaque date de decision, sans information future.
    seuil : seuil de passage au reequilibrage quotidien.

    Retourne les P&L et le nombre de reequilibrages
    pour chaque trajectoire.

    La volatilite de pricing reste constante afin de comparer
    uniquement l'effet de la frequence de couverture.
    """

    S = np.asarray(S, dtype=float)
    vols = np.asarray(volatilites_predites, dtype=float)

    if S.ndim != 2 or S.shape[1] < 2 or S.shape[0] == 0:
        raise ValueError("Format des trajectoires invalide.")

    if not np.all(np.isfinite(S)) or np.any(S <= 0):
        raise ValueError("Prix invalides.")

    if not np.all(np.isfinite([K, T, r, sigma_pricing, seuil])):
        raise ValueError("Parametres non finis.")

    if K <= 0 or T <= 0 or sigma_pricing <= 0 or seuil <= 0:
        raise ValueError("Parametres invalides.")

    if kind not in ("call", "put"):
        raise ValueError("Type d'option invalide.")

    n_paths, n_points = S.shape
    n = n_points - 1
    dt = T / n

    if vols.ndim == 1 and len(vols) == n:
        vols = np.broadcast_to(vols, (n_paths, n))

    if vols.shape != (n_paths, n):
        raise ValueError("Format des volatilites invalide.")

    if not np.all(np.isfinite(vols)) or np.any(vols < 0):
        raise ValueError("Volatilites predites invalides.")

    premium = bs_price(
        S[:, 0], K, T, r, sigma_pricing, kind
    )

    delta = greeks(
        S[:, 0], K, T, r, sigma_pricing, kind
    )["delta"]

    cash = premium - delta * S[:, 0]

    last = np.zeros(n_paths, dtype=int)
    counts = np.zeros(n_paths, dtype=int)

    for k in range(1, n):

        cash *= np.exp(r * dt)

        frequences = np.where(
            vols[:, k] >= seuil, 1, 5
        )

        masque = (k - last) >= frequences

        if np.any(masque):

            new_delta = greeks(
                S[masque, k],
                K,
                T - k * dt,
                r,
                sigma_pricing,
                kind,
            )["delta"]

            cash[masque] -= (
                new_delta - delta[masque]
            ) * S[masque, k]

            delta[masque] = new_delta
            last[masque] = k
            counts[masque] += 1

    cash *= np.exp(r * dt)

    if kind == "call":
        payoff_final = np.maximum(S[:, -1] - K, 0)
    else:
        payoff_final = np.maximum(K - S[:, -1], 0)

    pnl = cash + delta * S[:, -1] - payoff_final

    return {
        "pnl": pnl,
        "mean_pnl": float(np.mean(pnl)),
        "std_pnl": float(np.std(pnl)),
        "pnl_q05": float(np.quantile(pnl, 0.05)),
        "n_rebalances": counts,
        "mean_rebalances": float(np.mean(counts)),
    }