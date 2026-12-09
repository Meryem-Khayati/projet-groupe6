
import numpy as np

from odoo import models, fields
from odoo.exceptions import UserError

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

    final_pnl = fields.Float(
        string="Profit / Perte final"
    )

    mean_pnl = fields.Float(
        string="P&L moyen"
    )

    pnl_std = fields.Float(
        string="Écart-type du P&L"
    )

    initial_delta = fields.Float(
        string="Delta initial"
    )

    option_premium = fields.Float(
        string="Prime Black-Scholes"
    )

    rebalance_count = fields.Integer(
        string="Nombre de rééquilibrages",
        default=0
    )

    def action_compute_hedging(self):
        for rec in self:
            option = rec.option_id

            if not option:
                raise UserError(
                    "Veuillez sélectionner une option."
                )

            if option.S0 <= 0 or option.K <= 0 or option.T <= 0:
                raise UserError(
                    "Le prix du sous-jacent, le strike et la maturité "
                    "doivent être positifs."
                )

            if rec.quantity <= 0:
                raise UserError(
                    "La quantité vendue doit être positive."
                )

            if (
                rec.pricing_volatility <= 0
                or rec.realized_volatility <= 0
            ):
                raise UserError(
                    "Les deux volatilités doivent être "
                    "strictement positives."
                )

            if rec.n_steps <= 0 or rec.n_paths <= 0:
                raise UserError(
                    "Le nombre de pas et de trajectoires "
                    "doit être positif."
                )

            frequencies = {
                "daily": 1,
                "weekly": 5,
                "monthly": 21,
            }

            every = frequencies[rec.hedge_frequency]

            # Calcul de la prime Black-Scholes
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

            # Calcul du Delta initial avec la volatilité de pricing
            greek_values = greeks(
                option.S0,
                option.K,
                option.T,
                option.r,
                rec.pricing_volatility,
                option.option_type
            )

            rec.initial_delta = float(
                greek_values["delta"]
            )

            # Paramètres de simulation
            n_steps = rec.n_steps
            n_paths = rec.n_paths
            mu = option.r  # On suppose que le drift est égal au taux sans risque

            # Simulation GBM avec la volatilité réalisée
            paths = simulate_gbm(
                S0=option.S0,
                mu=mu,
                sigma=rec.realized_volatility,
                T=option.T,
                n=n_steps,
                n_paths=n_paths,
                seed=rec.seed
            )

            # Simulation de couverture Delta
            pnl = delta_hedge_paths(
                S=paths,
                K=option.K,
                T=option.T,
                r=option.r,
                sigma_pricing=rec.pricing_volatility,
                kind=option.option_type,
                every=every
            )

            # Résultats de la simulation
            rec.mean_pnl = (
                float(np.mean(pnl)) * rec.quantity
            )

            rec.pnl_std = (
                float(np.std(pnl)) * rec.quantity
            )

            # P&L moyen des trajectoires simulées
            rec.final_pnl = rec.mean_pnl

            # Nombre de rééquilibrages
            rec.rebalance_count = len(
                range(every, n_steps, every)
            )
