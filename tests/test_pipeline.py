import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline import compare, example, measures, prepare


class ComparisonTests(unittest.TestCase):
    def test_preparation_and_missing(self):
        df = example()
        clean, x, a = prepare(df, ["km","asking_price"], ["body"])
        self.assertEqual(a["km"]["imputed"], 1)
        self.assertEqual(a["body"]["imputed"], 1)
        self.assertEqual(a["asking_price"]["capped"], 1)
        self.assertTrue(np.isfinite(x).all())
        self.assertTrue(clean.notna().all().all())

    def test_reject_bad_inputs(self):
        for df, nums, cats in [(example(), ["no_column"], []), (example(), ["km","km"], []),
                                (pd.DataFrame({"a":[np.inf]*6}), ["a"], []),
                                (pd.DataFrame({"a":[" "]*6}), [], ["a"]),
                                (pd.DataFrame({"a":[1]*6}), ["a"], []),
                                (example().iloc[:3], ["km"], [])]:
            with self.subTest(nums=nums, cats=cats), self.assertRaises(ValueError):
                prepare(df, nums, cats)

    def test_model_choice_determinism_and_noise_metric(self):
        _, x, _ = prepare(example(), ["km","asking_price","model_year"], ["body"])
        a, m = compare(x)
        b, n = compare(x)
        self.assertEqual(m,n)
        self.assertEqual(len(a),5)
        self.assertTrue(2 <= m["kmeans"]["chosen_k"] <= 6)
        self.assertEqual(len(np.unique(a["kmeans"])), m["kmeans"]["chosen_k"])
        clean_x = np.repeat(np.array([[0.,0.],[10.,10.],[50.,50.]]), 10, axis=0)
        _, clean_metrics = compare(clean_x)
        self.assertEqual(clean_metrics["kmeans"]["chosen_k"],3)
        self.assertAlmostEqual(clean_metrics["kmeans"]["silhouette_assigned"],1)
        for key in a:
            np.testing.assert_array_equal(a[key],b[key])
        v = measures(x[:5], np.array([-1,-1,-1,-1,-1]))
        self.assertEqual(v["assigned_fraction"],0)
        self.assertIsNone(v["silhouette_assigned"])

    def test_entrypoint_custom_csv_feature_privacy_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            df = example(); df["ignored"] = "not-a-feature"
            df.to_csv(p/"data.csv", index=False)
            args = [sys.executable,"pipeline.py","--input",str(p/"data.csv"),"--numeric","km",
                    "asking_price","--categorical","body","--out",str(p/"output")]
            subprocess.run(args, check=True, capture_output=True)
            cleaned = pd.read_csv(p/"output/cleaned.csv")
            self.assertEqual(list(cleaned), ["km","asking_price","body"])
            self.assertNotIn("not-a-feature", (p/"output/cleaned.csv").read_text())
            ids = pd.read_csv(p/"output/labels.csv")
            self.assertEqual(list(ids.input_row),list(range(1,91)))
            self.assertEqual(len(ids.columns),6)
            report = json.loads((p/"output/comparison.json").read_text())
            self.assertEqual(report["source"],"user-supplied local CSV")
            self.assertEqual(subprocess.run(args, capture_output=True).returncode,2)

    def test_real_demo_cli(self):
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)/"demo"
            res = subprocess.run([sys.executable,"pipeline.py","--demo","--out",str(out)],
                                 check=True,capture_output=True,text=True)
            self.assertIn("90 rows, 5 models",res.stdout)
            self.assertEqual(json.loads((out/"comparison.json").read_text())["source"],"synthetic demo")

if __name__ == "__main__":
    unittest.main()
