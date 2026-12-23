
from odoo import models, fields, _
from odoo.exceptions import UserError


class HedgingWizard(models.TransientModel):
    _name = "cours.hedging.wizard"
    _description = "Assistant de simulation Delta Hedging"

    hedging_id = fields.Many2one(
        "cours.hedging",
        string="Simulation de couverture",
        required=True,
    )

    simulation_days = fields.Integer(
        string="Durée de simulation (jours)",
        default=30,
        required=True,
    )

    def action_run_simulation(self):
        self.ensure_one()

        if self.simulation_days != 30:
            raise UserError(_("La simulation doit durer 30 jours."))

        if not self.hedging_id:
            raise UserError(_("Veuillez sélectionner une simulation."))

        # La simulation détaillée jour par jour sera ajoutée
        # dans la prochaine étape.
        self.hedging_id.action_compute_hedging()

        return {
            "type": "ir.actions.act_window",
            "res_model": "cours.hedging",
            "view_mode": "form",
            "res_id": self.hedging_id.id,
            "target": "current",
        }
