# Fiche de passation — S4 Quant / Data

**Projet 6 : Delta-Hedging & Gestion du Risque**

**Responsable :** Khaoula

## 1. Objectifs

- Fournir une simulation de Delta-Hedging sur 30 jours de bourse.
- Développer une stratégie de rééquilibrage adaptative.
- Exploiter les prédictions du Random Forest.
- Comparer les stratégies fixe et adaptative sur les données AAPL.

## 2. Fichiers concernés

- `src/hedging.py` : fonctions de simulation et couverture adaptative.
- `src/comparaison_s4.py` : comparaison historique sur AAPL.
- `tests/test_hedging_s4.py` : tests unitaires.
- `docs/figures/` : graphiques et résultats financiers.

## 3. Stratégies

La stratégie fixe effectue un rééquilibrage tous les cinq jours de bourse.

La stratégie adaptative utilise un seuil configurable de 25 % appliqué au proxy annualisé de volatilité prédite. Elle choisit une fréquence quotidienne lorsque le seuil est atteint, et hebdomadaire sinon.

## 4. Exécution

Depuis la racine du projet :

```bash
python -m src.comparaison_s4
python -m pytest tests -v
```

## 5. Indicateurs financiers

- P&L moyen.
- Écart-type du P&L.
- Quantile à 5 %.
- Nombre moyen de rééquilibrages.

Les résultats numériques sont enregistrés dans `docs/figures/s4_resultats_comparaison.csv`.

## 6. Intégration Odoo

La fonction `simulation_30_jours()` peut être appelée par le Wizard Odoo.

Elle retourne notamment la prime, le Delta initial, les indicateurs financiers et les P&L individuels.

## 7. Limites et points de vigilance

- Les coûts de transaction ne sont pas pris en compte.
- Le seuil de 25 % est une hypothèse expérimentale configurable.
- La cible du Random Forest est le rendement absolu du lendemain. Son annualisation constitue un proxy de volatilité, et non une estimation directe de son écart-type.
- La comparaison repose sur des fenêtres historiques hors échantillon.
- L'intégration effective dans Odoo reste à valider avec le responsable de cette partie.
