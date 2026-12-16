
import os
import numpy as np

from odoo import models, fields
from odoo.exceptions import UserError

from .ml import load_model, predire_volatilite, load_aapl

from ..tools import (
    simulate_gbm,
    delta_hedge_paths,
    bs_price,
    greeks,
)


class CoursHedging(models.Model):
    _name = "cours.hedging"
    _description = "Simulation de couverture Delta"

    name = fields.Char(
        string="Référence",
        required=True
    )

    option_id = fields.Many2one(
        "cours.option",
        string="Option concernée",
        required=True
    )

    quantity = fields.Float(
        string="Quantité d'options vendues",
        default=1.0
    )

    pricing_volatility = fields.Float(
        string="Volatilité de pricing"
    )

    realized_volatility = fields.Float(
        string="Volatilité réalisée"
    )

    use_ai = fields.Boolean(
        string="Activer la prédiction IA",
        default=True
    )

    predicted_volatility = fields.Float(
        string="Volatilité prédite par Random Forest",
        readonly=True
    )

    hedge_frequency = fields.Selection(
        [
            ("daily", "Quotidienne"),
            ("weekly", "Hebdomadaire"),
            ("monthly", "Mensuelle"),
        ],
        string="Fréquence de couverture",
        default="daily",
        required=True
    )

    n_steps = fields.Integer(
        string="Nombre de pas",
        default=252,
        required=True
    )

    n_paths = fields.Integer(
        string="Nombre de trajectoires",
        default=1000,
        required=True
    )

    seed = fields.Integer(
        string="Graine aléatoire",
        default=42
    )

    final_pnl = fields.Float(string="Profit / Perte final")
    mean_pnl = fields.Float(string="P&L moyen")
    pnl_std = fields.Float(string="Écart-type du P&L")
    initial_delta = fields.Float(string="Delta initial")
    option_premium = fields.Float(string="Prime Black-Scholes")

    rebalance_count = fields.Integer(
        string="Nombre de rééquilibrages",
        default=0
    )

    daily_result_ids = fields.One2many(
        "cours.hedging.daily",
        "hedging_id",
        string="Résultats journaliers"
    )

    def action_compute_hedging(self):
        for rec in self:
            option = rec.option_id

            if not option:
                raise UserError("Veuillez sélectionner une option.")

            if option.S0 <= 0 or option.K <= 0 or option.T <= 0:
                raise UserError(
                    "Le prix du sous-jacent, le strike et la maturité "
                    "doivent être positifs."
                )

            if rec.quantity <= 0:
                raise UserError("La quantité vendue doit être positive.")

            # Prédiction de volatilité avec Random Forest
            if rec.use_ai:
                base_dir = os.path.dirname(__file__)
                model_path = os.path.join(
                    base_dir, "rf_model", "rf_vol.joblib"
                )
                data_path = os.path.join(
                    base_dir, "rf_model", "aapl.csv"
                )

                try:
                    rf = load_model(model_path)
                    historique = load_aapl(data_path)
                    prediction = predire_volatilite(rf, historique)

                    if prediction <= 0:
                        raise ValueError(
                            "La volatilité prédite doit être positive."
                        )

                    rec.predicted_volatility = prediction
                    rec.realized_volatility = prediction

                    # Adaptation automatique de la fréquence
                    if prediction >= 0.30:
                        rec.hedge_frequency = "daily"
                    elif prediction >= 0.18:
                        rec.hedge_frequency = "weekly"
                    else:
                        rec.hedge_frequency = "monthly"

                except Exception as exc:
                    raise UserError(
                        "Erreur lors de la prédiction Random Forest : %s"
                        % str(exc)
                    )

            if (
                rec.pricing_volatility <= 0
                or rec.realized_volatility <= 0
            ):
                raise UserError(
                    "Les deux volatilités doivent être strictement positives."
                )

            if rec.n_steps <= 0 or rec.n_paths <= 0:
                raise UserError(
                    "Le nombre de pas et de trajectoires doit être positif."
                )

            frequencies = {
                "daily": 1,
                "weekly": 5,
                "monthly": 21,
            }

            every = frequencies[rec.hedge_frequency]

            # Prime Black-Scholes
            rec.option_premium = float(
                bs_price(
                    option.S0,
                    option.K,
                    option.T,
                    option.r,
                    rec.pricing_volatility,
                    option.option_type
                )
            )

            # Delta initial
            greek_values = greeks(
                option.S0,
                option.K,
                option.T,
                option.r,
                rec.pricing_volatility,
                option.option_type
            )

            rec.initial_delta = float(greek_values["delta"])

            # Paramètres de simulation
            n_steps = rec.n_steps
            n_paths = rec.n_paths
            mu = option.r

            # Simulation GBM
            paths = simulate_gbm(
                S0=option.S0,
                mu=mu,
                sigma=rec.realized_volatility,
                T=option.T,
                n=n_steps,
                n_paths=n_paths,
                seed=rec.seed
            )

            # Couverture Delta
            pnl = delta_hedge_paths(
                S=paths,
                K=option.K,
                T=option.T,
                r=option.r,
                sigma_pricing=rec.pricing_volatility,
                kind=option.option_type,
                every=every
            )

            # Résultats financiers
            rec.mean_pnl = float(np.mean(pnl)) * rec.quantity
            rec.pnl_std = float(np.std(pnl)) * rec.quantity
            rec.final_pnl = rec.mean_pnl

            rec.rebalance_count = len(
                range(every, n_steps, every)
            )

            # Simulation journalière sur 30 jours
            daily_days = 30

            if option.T <= daily_days / 252:
                raise UserError(
                    "La maturité de l'option doit dépasser "
                    "30 jours de bourse."
                )

            daily_paths = simulate_gbm(
                S0=option.S0,
                mu=mu,
                sigma=rec.realized_volatility,
                T=daily_days / 252,
                n=daily_days,
                n_paths=n_paths,
                seed=rec.seed
            )

            # Supprimer les anciens résultats
            rec.daily_result_ids.unlink()

            daily_values = []

            for day in range(daily_days + 1):
                remaining_T = option.T - day / 252
                prices = daily_paths[:, day]

                delta_values = greeks(
                    prices,
                    option.K,
                    remaining_T,
                    option.r,
                    rec.pricing_volatility,
                    option.option_type
                )["delta"]

                avg_price = float(np.mean(prices))
                avg_delta = float(np.mean(delta_values))

                daily_values.append({
                    "hedging_id": rec.id,
                    "day": day,
                    "stock_price": avg_price,
                    "delta": avg_delta,
                    "hedge_position": avg_delta * rec.quantity,
                })

            self.env["cours.hedging.daily"].create(daily_values)


class CoursHedgingDaily(models.Model):
    _name = "cours.hedging.daily"
    _description = "Résultat journalier du Delta Hedging"
    _order = "day asc"

    hedging_id = fields.Many2one(
        "cours.hedging",
        string="Simulation",
        required=True,
        ondelete="cascade"
    )

    day = fields.Integer(
        string="Jour",
        required=True
    )

    stock_price = fields.Float(
        string="Prix du sous-jacent",
        digits=(16, 4)
    )

    delta = fields.Float(
        string="Delta",
        digits=(16, 6)
    )

    hedge_position = fields.Float(
        string="Position de couverture",
        digits=(16, 6)
    )
