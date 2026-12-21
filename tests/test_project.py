import unittest
from io import BytesIO

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from excel_export import build_excel
from streamlit.testing.v1 import AppTest
from segmentation import ROOT, evaluate, load_assets, simulate
from segment_profiles import profiles


class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw, cls.scaled, cls.scaler, cls.models, cls.meta = load_assets()

    def test_rfm(self):
        self.assertEqual(self.raw.shape, (4334, 3))
        self.assertEqual(int(self.raw.Frequency.sum()), 18402)
        np.testing.assert_allclose(self.scaler.transform(np.log1p(self.raw)), self.scaled, rtol=0, atol=1e-12)

    def test_coverage(self):
        for k, m in self.models.items():
            seg = profiles(self.raw, self.scaled, k, m.labels_)
            self.assertEqual(sum(s["n"] for s in seg.values()), len(self.raw))
            self.assertEqual(self.meta[k]["scores"]["n"], int(sum(m.labels_ != -1)))

    def test_reference_dbscan(self):
        y = self.models["dbscan"].labels_
        self.assertEqual(pd.Series(y).value_counts().to_dict(), {0:1866, 1:1477, 2:820, -1:171})
        scores = evaluate(self.scaled, y)
        self.assertAlmostEqual(scores["silhouette"], .17610106, places=6)
        self.assertAlmostEqual(scores["dbi"], 1.697594, places=6)

    def test_team_models(self):
        self.assertEqual(set(self.models), {"dbscan", "kmeans", "agglomerative"})
        for key, counts, silhouette, dbi in (
            ("kmeans", [2672, 1662], .4328, .8904),
            ("agglomerative", [3223, 1111], .4343, .8487),
        ):
            with self.subTest(model=key):
                labels = self.models[key].labels_
                np.testing.assert_array_equal(np.bincount(labels), counts)
                scores = self.meta[key]["scores"]
                self.assertAlmostEqual(scores["silhouette"], silhouette, places=4)
                self.assertAlmostEqual(scores["dbi"], dbi, places=4)
                seg = profiles(self.raw, self.scaled, key, labels)
                self.assertEqual(seg[0]["name"], "Kurang aktif / nilai rendah")
                self.assertEqual(seg[1]["name"], "Aktif / nilai tinggi")

    def test_simulation(self):
        orig = self.scaler.mean_.copy()
        for values, expected in (
            ((10, 12, 4500), (0, 1, 1)),
            ((300, 1, 100), (1, 0, 0)),
            ((10, 12, 50000), (-1, 1, 1)),
            ((76, 4, 1437.24), (0, 1, 0)),
        ):
            with self.subTest(rfm=values):
                result = simulate(values, self.scaled, self.scaler, self.models)
                self.assertEqual(tuple(result[k][0] for k in ("dbscan", "kmeans", "agglomerative")), expected)
        np.testing.assert_array_equal(orig, self.scaler.mean_)

    def test_invalid_inputs(self):
        for bad in ((-1,1,1), (1,0,3), (1,1,0), (1,1,np.inf), (1,2.3,1)):
            with self.assertRaises(ValueError):
                simulate(bad, self.scaled, self.scaler, self.models)

    def test_degenerate_group(self):
        self.assertIsNone(evaluate(self.scaled, np.zeros(len(self.raw), int))["dbi"])

    def test_dbscan_core(self):
        m = self.models["dbscan"]
        self.assertEqual((m.eps, m.min_samples), (.35, 6))
        np.testing.assert_allclose(m.components_, self.scaled.values[m.core_sample_indices_])

    def test_excel_download(self):
        segments = {k: profiles(self.raw, self.scaled, k, m.labels_) for k, m in self.models.items()}
        scores = {k: meta["scores"] for k, meta in self.meta.items()}
        data = build_excel(self.raw, self.models, segments, self.meta, scores, False)
        book = load_workbook(BytesIO(data))
        customers, comparison = book["Pelanggan"], book["Perbandingan"]
        self.assertEqual(customers.max_row, len(self.raw) + 1)
        self.assertEqual(customers.freeze_panes, "B2")
        self.assertEqual(customers.tables["SegmenPelanggan"].autoFilter.ref, customers.dimensions)
        self.assertIn("£", customers["D2"].number_format)
        for i, row in enumerate(customers.iter_rows(min_row=2, values_only=True)):
            self.assertEqual(row[0], self.raw.index[i])
            self.assertAlmostEqual(row[3], self.raw.Monetary.iat[i], places=2)
            for j, (key, model) in enumerate(self.models.items()):
                label = model.labels_[i]
                self.assertEqual(row[4 + 3*j], label)
                self.assertEqual(row[5 + 3*j], segments[key][label]["name"])
        self.assertEqual(comparison["D5"].value, 171)
        self.assertEqual(comparison["E6"].value, len(self.raw))
        self.assertAlmostEqual(comparison["F6"].value, scores["kmeans"]["silhouette"])
        book.close()

    def test_pages(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=25).run()
        self.assertFalse(app.exception or app.error)
        self.assertEqual(app.get("download_button")[0].label, "Unduh Excel")
        self.assertEqual(app.selectbox(key="modelPlot").options, ["DBSCAN", "K-Means", "Agglomerative"])
        app.selectbox(key="modelPlot").select("kmeans").run()
        self.assertEqual(app.session_state["algorithm"], "kmeans")
        app.button(key="goprofil").click().run()
        app.selectbox(key="modelProfile").select("agglomerative").run()
        self.assertEqual(app.session_state["algorithm"], "agglomerative")
        self.assertFalse(app.exception or app.error)
        app.button(key="gosimulasi").click().run()
        app.number_input(key="amount").set_value(50000.0)
        next(b for b in app.button if "Cek Segmen" in b.label).click().run()
        self.assertFalse(app.exception or app.error)
        self.assertEqual(app.session_state["sample"], (10, 12, 50000))


if __name__ == "__main__":
    unittest.main()
