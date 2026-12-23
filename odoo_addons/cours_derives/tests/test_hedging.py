import math

from odoo.tests import tagged
from odoo.tests.common import TransactionCase
from odoo.tools import mute_logger


@tagged("post_install", "-at_install")
class TestCoursHedging(TransactionCase):

    # Valeurs de reference Black-Scholes (sans dividende) pour
    # S0=100, K=100, T=1, r=0.05, sigma=0.2
    CALL_PREMIUM = 10.450584
    PUT_PREMIUM = 5.573526

    def setUp(self):
        super().setUp()
        self.option = self._creer_option("call", S_T=110.0)

    def _creer_option(self, option_type, S_T):
        # La prime n'est pas saisie : elle est calculee par le modele
        return self.env["cours.option"].create({
            "name": "%s test" % option_type,
            "option_type": option_type,
            "S0": 100.0,
            "K": 100.0,
            "T": 1.0,
            "r": 0.05,
            "sigma": 0.2,
            "S_T": S_T,
        })

    # ---------- cours.option (TP 0) ----------
    def test_payoff_call(self):
        self.assertAlmostEqual(self.option.premium, self.CALL_PREMIUM, places=4)
        self.assertAlmostEqual(self.option.payoff, 10.0)
        self.assertAlmostEqual(self.option.profit, 10.0 - self.CALL_PREMIUM, places=4)

    def test_payoff_put(self):
        put = self._creer_option("put", S_T=90.0)
        self.assertAlmostEqual(put.premium, self.PUT_PREMIUM, places=4)
        self.assertAlmostEqual(put.payoff, 10.0)
        self.assertAlmostEqual(put.profit, 10.0 - self.PUT_PREMIUM, places=4)

    def test_theta_calcule(self):
        # Un call europeen sans dividende, avec r > 0, a un theta negatif
        self.assertLess(self.option.theta, 0.0)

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