import math

from odoo.tests import tagged
from odoo.tests.common import TransactionCase
from odoo.tools import mute_logger


@tagged("post_install", "-at_install")
class TestCoursHedging(TransactionCase):

    def setUp(self):
        super().setUp()
        self.option = self.env["cours.option"].create({
            "name": "Call test",
            "option_type": "call",
            "K": 100.0,
            "S_T": 110.0,
            "premium": 5.0,
        })

    # ---------- cours.option (TP 0) ----------
    def test_payoff_call(self):
        self.assertAlmostEqual(self.option.payoff, 10.0)
        self.assertAlmostEqual(self.option.profit, 5.0)

    def test_payoff_put(self):
        put = self.env["cours.option"].create({
            "name": "Put test", "option_type": "put",
            "K": 100.0, "S_T": 90.0, "premium": 3.0,
        })
        self.assertAlmostEqual(put.payoff, 10.0)
        self.assertAlmostEqual(put.profit, 7.0)

    def test_parite_call_put(self):
        C, S0, K, r, T = 10.0, 100.0, 100.0, 0.03, 1.0
        put = self.env["cours.option"].put_par_parite(C, S0, K, r, T)
        self.assertAlmostEqual(put, C - S0 + K * math.exp(-r * T), places=8)

    # ---------- cours.hedging ----------
    def test_creation_valeurs_par_defaut(self):
        rec = self.env["cours.hedging"].create({
            "name": "H1", "option_id": self.option.id,
        })
        self.assertEqual(rec.quantity, 1.0)
        self.assertEqual(rec.hedge_frequency, "daily")
        self.assertEqual(rec.rebalance_count, 0)

    def test_frequence_invalide(self):
        with self.assertRaises(Exception):
            self.env["cours.hedging"].create({
                "name": "H2", "option_id": self.option.id,
                "hedge_frequency": "yearly",
            })

    @mute_logger("odoo.sql_db")
    def test_option_obligatoire(self):
        with self.assertRaises(Exception), self.cr.savepoint():
            self.env["cours.hedging"].create({"name": "H3"})