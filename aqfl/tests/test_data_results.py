import unittest
from pathlib import Path

from aqfl.attacks import MALICIOUS_CLIENTS
from aqfl.data import client_partition, load_ulb
from aqfl.results import load_result, result_path


PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT.parent / "Data"


class DataAndResultsChecks(unittest.TestCase):
    @unittest.skipUnless((DATA / "European Credit Card Fraud Transaction" / "creditcard.csv").is_file(), "European ULB data unavailable")
    def test_ulb_split_and_partitions(self):
        inputs, labels, features, weight = load_ulb(DATA)
        self.assertEqual([len(labels[name]) for name in ["training", "validation", "test"]], [205061, 22784, 56962])
        self.assertEqual(inputs["training"].shape[1], 29)
        self.assertEqual(MALICIOUS_CLIENTS, [1, 7])
        for partition in ["IID", "10", "1"]:
            first = client_partition(labels["training"], partition)
            self.assertTrue((first == client_partition(labels["training"], partition)).all())
            self.assertEqual(len(first), 205061)
            if partition == "1": self.assertEqual([(first == client).sum() for client in range(10)], [14037, 18381, 52223, 3769, 16970, 27985, 14369, 33853, 9021, 14453])
        self.assertGreater(weight, 500)

    @unittest.skipUnless((PROJECT / "results" / "smoke_european_ulb_c1_iid_seed0").is_dir(), "Run a clean smoke check first")
    def test_completed_smoke_records(self):
        path = PROJECT / "results" / "smoke_european_ulb_c1_iid_seed0"
        self.assertNotEqual(path, result_path(PROJECT / "results", "European ULB", "C1", "IID", 0, True, "cpu"))
        loaded, tables = load_result(path)
        self.assertEqual(loaded["status"], "complete")
        self.assertEqual(len(tables["round_metrics"]), 1)
        self.assertEqual(len(tables["selection_metrics"]), 1)
        row = tables["round_metrics"].iloc[0]
        parts = ["client_to_server_bytes", "server_to_client_bytes", "server_to_committee_bytes", "committee_to_committee_bytes", "committee_to_server_bytes"]
        self.assertEqual(row[parts].sum(), row["total_protocol_bytes"])
        self.assertAlmostEqual(row["communication_expansion"], row["total_protocol_bytes"] / row["plaintext_reference_bytes"])

    @unittest.skipUnless((PROJECT / "results" / "smoke_european_ulb_c2-bd1_iid_seed0").is_dir(), "Run an attacked smoke check first")
    def test_attacked_smoke_records(self):
        path = PROJECT / "results" / "smoke_european_ulb_c2-bd1_iid_seed0"
        loaded, tables = load_result(path)
        self.assertEqual(loaded["status"], "complete")
        self.assertEqual(len(tables["round_metrics"]), 1)
        self.assertEqual(len(tables["backdoor_asr"]), 1)
        self.assertEqual(tables["backdoor_asr"].iloc[0]["trigger"], "C2-BD1")

    @unittest.skipUnless((PROJECT / "results" / "smoke_ieee-cis_c1_iid_seed0").is_dir(), "Run an IEEE-CIS smoke check first")
    def test_ieee_smoke_dimensions(self):
        _, tables = load_result(PROJECT / "results" / "smoke_ieee-cis_c1_iid_seed0")
        self.assertEqual(len(tables["round_metrics"]), 1)
        self.assertEqual(len(tables["selection_metrics"]), 1)
        self.assertEqual(tables["seed_metrics"].iloc[0]["device"], "cuda")

    @unittest.skipUnless((PROJECT / "results" / "smoke_european_ulb_c1_iid_seed0_cpu").is_dir(), "Run a CPU smoke check first")
    def test_cpu_result_is_separate(self):
        _, tables = load_result(PROJECT / "results" / "smoke_european_ulb_c1_iid_seed0_cpu")
        self.assertEqual(tables["seed_metrics"].iloc[0]["device"], "cpu")
        self.assertEqual(len(tables["round_metrics"]), 1)


if __name__ == "__main__": unittest.main()
