import unittest
from unittest.mock import patch

from bench.files import CONFIG, DATA, ROOT, read, reproduction_source, rows
from bench.study import confirm


class Release(unittest.TestCase):
    def test_reproduction_lock(self):
        matrix = CONFIG / "final_comparison.yaml"
        self.assertEqual(reproduction_source(matrix), read(CONFIG / "reproduction.json")["source_sha256"])
        with patch("bench.files.source_state", return_value={"sha256": "changed"}):
            with self.assertRaises(ValueError):
                reproduction_source(matrix)

    def test_published_pairs(self):
        baseline = ROOT / "results/baseline"
        runs = [r for r in rows(baseline / "runs.jsonl") if r["stage"] == "confirm"]
        self.assertEqual(sum(r["completed"] for r in runs), 1800)
        for result in read(baseline / "comparisons.json"):
            def rates(name):
                return {r["repetition"]: r["completed_per_s"] for r in runs if r["condition"] == name}
            base, other = rates("B0"), rates(result["candidate"])
            self.assertEqual([other[i] / base[i] for i in (1, 2, 3)], result["throughput_ratio_by_rep"])
            self.assertEqual(len(rows(ROOT / result["paired_file"])), result["unique_pages"])

    @unittest.skipUnless((DATA / "eval_manifest.jsonl").exists(), "requires prepared DocVQA data")
    def test_reproduction_order_without_serving(self):
        with patch("bench.study.run") as run:
            confirm(reproduce=True)
        self.assertEqual(run.call_count, 9)
        orders = read(CONFIG / "final_comparison.yaml")["orders"]
        for call in run.call_args_list:
            config, pages, clients = call.args
            self.assertEqual(clients, 4)
            self.assertEqual([page["sample_id"] for page in pages], orders[config["repetition"] - 1]["samples"])
