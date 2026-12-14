
"""
S4 - Comparaison des strategies fixe et adaptative sur AAPL.
Projet 6 - Delta-Hedging & Gestion du Risque.
Role : Quant / Data.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.ml import build_features, train_random_forest
from src.pricing import delta_hedge_paths
from src.hedging import delta_hedge_adaptatif


ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "docs" / "figures"


def statistiques(pnl, rebalances):
    """Calcule les indicateurs financiers d'une strategie."""

    return {
        "P&L moyen": float(np.mean(pnl)),
        "Ecart-type": float(np.std(pnl)),
        "Quantile 5%": float(np.quantile(pnl, 0.05)),
        "Reequilibrages moyens": float(np.mean(rebalances)),
    }


def comparer_strategies(seuil=0.25):
    """
    Compare deux strategies sur des fenetres historiques AAPL
    de 30 jours, dans la periode de test du Random Forest.

    Le modele est entraine uniquement sur les donnees passees.
    Les predictions journalieres sont converties en proxy
    annualise par multiplication par sqrt(252).
    """

    # 1. Chargement des donnees AAPL

    df = pd.read_csv(ROOT / "data" / "aapl.csv")

    df["Date"] = pd.to_datetime(
        df["Date"], utc=True
    )

    df = (
        df.sort_values("Date")
        .drop_duplicates("Date")
        .set_index("Date")
    )

    df = df.dropna(subset=["Close", "Volume"])

    # 2. Construction des variables IA

    features = build_features(
        df["Close"],
        df["Volume"],
    )

    X = features.drop(columns=["target"])
    y = features["target"]

    cut = int(len(features) * 0.8)

    # Exclusion de la derniere cible d'entrainement
    # pour eviter une fuite a la frontiere du test.

    X_train = X.iloc[:cut - 1]
    y_train = y.iloc[:cut - 1]
    X_test = X.iloc[cut:]

    # 3. Entrainement du Random Forest

    rf = train_random_forest(X_train, y_train)

    predictions = rf.predict(X_test)

    # Proxy journalier vers proxy annualise

    vols_predites = pd.Series(
        np.maximum(predictions, 0) * np.sqrt(252),
        index=X_test.index,
        name="volatilite_predite",
    )

    # 4. Parametres financiers

    n = 30
    T = n / 252
    r = 0.03

    pnl_fixe = []
    pnl_adaptatif = []
    counts = []

    # Fenetres historiques non chevauchantes

    for i in range(0, len(X_test) - n, n):

        dates = X_test.index[i:i + n + 1]

        prix = df.loc[
            dates, "Close"
        ].to_numpy(dtype=float)

        S = prix.reshape(1, -1)

        S0 = prix[0]
        K = S0

        # Volatilite historique connue au debut
        # de chaque fenetre.

        sigma = float(
            features.loc[dates[0], "vol_20"]
        )

        sigma = max(sigma, 1e-6)

        vols = vols_predites.loc[
            dates[:-1]
        ].to_numpy()

        # 5. Strategie fixe hebdomadaire

        fixe = delta_hedge_paths(
            S,
            K,
            T,
            r,
            sigma,
            kind="call",
            every=5,
        )

        # 6. Strategie adaptative

        adaptatif = delta_hedge_adaptatif(
            S,
            K,
            T,
            r,
            sigma,
            vols,
            seuil=seuil,
            kind="call",
        )

        pnl_fixe.append(float(fixe[0]))

        pnl_adaptatif.append(
            float(adaptatif["pnl"][0])
        )

        counts.append(
            int(adaptatif["n_rebalances"][0])
        )

    if not pnl_fixe:
        raise ValueError(
            "Pas assez de donnees pour une fenetre de 30 jours."
        )

    pnl_fixe = np.array(pnl_fixe)
    pnl_adaptatif = np.array(pnl_adaptatif)
    counts = np.array(counts)

    # 7. Comparaison des resultats

    resultats = pd.DataFrame({
        "Fixe": statistiques(pnl_fixe, 5),
        "Adaptative": statistiques(
            pnl_adaptatif, counts
        ),
    }).T

    print("\n===== COMPARAISON S4 AAPL =====")
    print("Nombre de fenetres :", len(pnl_fixe))
    print("Seuil :", seuil)
    print(resultats.round(4).to_string())

    FIGURES.mkdir(parents=True, exist_ok=True)

    resultats.to_csv(
        FIGURES / "s4_resultats_comparaison.csv"
    )

    # 8. Graphique des distributions de P&L

    bins = np.histogram_bin_edges(
        np.concatenate([pnl_fixe, pnl_adaptatif]),
        bins=10,
    )

    plt.figure(figsize=(10, 6))

    plt.hist(
        pnl_fixe,
        bins=bins,
        alpha=0.6,
        label="Fixe",
        color="steelblue",
    )

    plt.hist(
        pnl_adaptatif,
        bins=bins,
        alpha=0.6,
        label="Adaptative",
        color="darkorange",
    )

    plt.axvline(0, color="black", linestyle="--")
    plt.title("AAPL - Distribution du P&L")
    plt.xlabel("P&L par option")
    plt.ylabel("Frequence")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURES / "s4_comparaison_pnl.png",
        dpi=200,
    )

    plt.close()

    # 9. Graphique des indicateurs financiers

    resultats[
        ["P&L moyen", "Ecart-type", "Quantile 5%"]
    ].plot(
        kind="bar",
        figsize=(10, 6),
        rot=0,
    )

    plt.title("AAPL - Comparaison des strategies")
    plt.ylabel("Valeur monetaire")
    plt.axhline(0, color="black", linewidth=0.8)
    plt.tight_layout()

    plt.savefig(
        FIGURES / "s4_comparaison_risque.png",
        dpi=200,
    )

    plt.close()

    # 10. Graphique de la volatilite predite

    plt.figure(figsize=(12, 6))

    plt.plot(
        vols_predites.index,
        vols_predites.values * 100,
        label="Proxy annualise predit par RF",
    )

    plt.axhline(
        seuil * 100,
        color="red",
        linestyle="--",
        label="Seuil adaptatif",
    )

    plt.title("AAPL - Signal de reequilibrage adaptatif")
    plt.xlabel("Date")
    plt.ylabel("Proxy de volatilite (%)")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURES / "s4_frequence_adaptative.png",
        dpi=200,
    )

    plt.close()

    print("\nGraphiques et resultats enregistres.")

    return resultats


if __name__ == "__main__":
    comparer_strategies()
