import unittest
from pathlib import Path

import pandas as pd

from aqfl.results import load_result


PROJECT = Path(__file__).resolve().parents[1]
REFERENCE = PROJECT.parent / "notebooks" / "results"


class NotebookComparison(unittest.TestCase):
    def compare(self, condition, folder, prefix):
        result = PROJECT / "results" / f"european_ulb_{condition.lower()}_iid_seed0"
        reference = REFERENCE / folder
        if not result.is_dir() or not reference.is_dir(): self.skipTest("Completed result and notebook reference required")
        _, tables = load_result(result)
        saved = pd.read_csv(reference / f"{prefix}_seed_metrics.csv", dtype={"partition": str})
        query = 'dataset == "European ULB" and partition == "IID" and seed == 0'
        if condition != "C1": query += f' and condition == "{condition}"'
        notebook = saved.query(query).iloc[0]
        package = tables["seed_metrics"].iloc[0]
        self.assertEqual(package["best_round"], notebook["best_round"])
        for metric in ["validation_auc_roc", "validation_average_precision", "test_auc_roc", "test_average_precision"]:
            self.assertLess(abs(package[metric] - notebook[metric]), 0.00005)
        selection = pd.read_csv(reference / f"{prefix}_selection_metrics.csv", dtype={"partition": str}).query(query)
        self.assertEqual(tables["selection_metrics"]["selected_clients"].tolist(), selection["selected_clients"].tolist())
        if condition == "C2-BD1":
            backdoor = tables["backdoor_asr"].iloc[0]
            saved_backdoor = pd.read_csv(reference / "c7_backdoor_asr.csv", dtype={"partition": str}).query(query).iloc[0]
            self.assertLess(abs(backdoor["asr"] - saved_backdoor["asr"]), 0.00005)
            self.assertAlmostEqual(backdoor["asr"], backdoor["successful_evasions"] / backdoor["eligible_frauds"])

    def test_clean_ulb(self):
        self.compare("C1", "aqfl_clean", "c6")

    def test_backdoor_ulb(self):
        self.compare("C2-BD1", "aqfl_attacked", "c7")


if __name__ == "__main__": unittest.main()
