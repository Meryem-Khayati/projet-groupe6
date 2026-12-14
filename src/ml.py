"""
src/ml.py - Features et Random Forest pour la prévision de volatilité
Groupe 6 : Delta-Hedging - rôle Ingénieur IA / Testeur

Toutes les volatilités (features, cible, référence, prédiction) sont ANNUALISÉES.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

ANNUALISATION = np.sqrt(252)

GRILLE = {
    "n_estimators": [100, 300],
    "max_depth": [3, 5, 10],
    "min_samples_leaf": [1, 5, 20],
}


def load_aapl(path="data/aapl.csv"):
    """Charge les prix AAPL (colonnes Open, High, Low, Close, Volume)."""
    return pd.read_csv(path, index_col=0, parse_dates=True)


def _features(px, volume, high=None, low=None):
    """Variables explicatives connues à la date t (aucune donnée future)."""
    df = pd.DataFrame({"ret": np.log(px / px.shift(1)), "volume": volume})
    df["ret_lag1"] = df["ret"].shift(1)
    for w in (5, 10, 20):
        df[f"vol_{w}"] = df["ret"].rolling(w).std() * ANNUALISATION
    if high is not None and low is not None:
        df["amplitude"] = (high - low) / px
    return df


def build_features(px, volume, high=None, low=None):
    """
    Construit les features et la cible, sans NaN.
    La cible est |rendement de demain| annualisé (proxy de la vol réalisée).
    """
    df = _features(px, volume, high, low)
    df["target"] = df["ret"].abs().shift(-1) * ANNUALISATION
    return df.dropna()


def split_chronologique(df, test_ratio=0.2):
    """Découpage chronologique (pas de shuffle). Retourne X_tr, X_te, y_tr, y_te."""
    X = df.drop(columns=["target"])
    y = df["target"]
    cut = int(len(df) * (1 - test_ratio))
    return X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:]


def train_random_forest(X_tr, y_tr, n_estimators=200, random_state=42):
    """Entraîne un RandomForestRegressor à paramètres fixes."""
    rf = RandomForestRegressor(n_estimators=n_estimators, random_state=random_state, n_jobs=-1)
    rf.fit(X_tr, y_tr)
    return rf


def search_random_forest(X_tr, y_tr, grille=None, n_splits=5):
    """Recherche d'hyperparamètres avec validation chronologique."""
    recherche = GridSearchCV(
        RandomForestRegressor(random_state=42),
        grille or GRILLE,
        cv=TimeSeriesSplit(n_splits=n_splits),
        scoring="neg_mean_squared_error",
        n_jobs=-1,
    )
    recherche.fit(X_tr, y_tr)
    return recherche.best_estimator_, recherche.best_params_


def evaluate(rf, X_te, y_te):
    """Retourne (rmse_rf, rmse_baseline) où baseline = vol_5 de la veille."""
    y_pred = rf.predict(X_te)
    rmse_rf = float(np.sqrt(mean_squared_error(y_te, y_pred)))
    rmse_baseline = float(np.sqrt(mean_squared_error(y_te, X_te["vol_5"])))
    return rmse_rf, rmse_baseline


def evaluate_complet(rf, X_te, y_te):
    """MAE et RMSE du modèle et de la référence."""
    rmse_rf, rmse_ref = evaluate(rf, X_te, y_te)
    return {
        "rf": {"mae": float(mean_absolute_error(y_te, rf.predict(X_te))), "rmse": rmse_rf},
        "reference": {"mae": float(mean_absolute_error(y_te, X_te["vol_5"])), "rmse": rmse_ref},
    }


def save_model(rf, path="models/rf_vol.joblib"):
    """Sauvegarde le modèle (crée le dossier si besoin)."""
    import os

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    joblib.dump(rf, path)


def load_model(path="models/rf_vol.joblib"):
    """Recharge un modèle sauvegardé."""
    return joblib.load(path)


def predire_volatilite(rf, historique):
    """
    Volatilité annualisée prévue pour le lendemain (fonction pour le Wizard).
    historique : DataFrame avec Close, Volume, High, Low (au moins 21 jours).
    """
    if len(historique) < 21:
        raise ValueError("Il faut au moins 21 jours d'historique.")
    df = _features(
        historique["Close"], historique["Volume"], historique["High"], historique["Low"]
    )
    derniere = df[list(rf.feature_names_in_)].iloc[[-1]]
    if derniere.isna().any().any():
        raise ValueError("Données manquantes dans l'historique récent.")
    return float(rf.predict(derniere)[0])


if __name__ == "__main__":
    px = load_aapl()
    data = build_features(px["Close"], px["Volume"], px["High"], px["Low"])
    X_tr, X_te, y_tr, y_te = split_chronologique(data)
    modele, params = search_random_forest(X_tr, y_tr)
    print("Meilleurs paramètres :", params)
    for nom, scores in evaluate_complet(modele, X_te, y_te).items():
        print(f"{nom:10s} MAE={scores['mae']:.4f}  RMSE={scores['rmse']:.4f}")
    save_model(modele)
    print("Modèle sauvegardé dans models/rf_vol.joblib")