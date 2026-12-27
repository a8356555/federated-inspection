"""The whole run on fake pictures, with the real NVFlare simulator."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from fedcrack.data import COMPANIES
from fedcrack.experiment import METHODS, run, train
from fedcrack.model import CrackNet, new_model, predict
from tests.fake import write_zip

EPOCHS = 3


class PipelineTest(unittest.TestCase):
    out: Path

    @classmethod
    def setUpClass(cls) -> None:
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        root = Path(folder.name)
        write_zip(root / "fake.zip")
        cls.results = run(root / "fake.zip", root / "work", seeds=(0, 1), epochs=EPOCHS, draws=20)
        (cls.out,) = (root / "work").glob("run-*")

    def test_every_approach_is_scored_for_every_company_and_seed(self) -> None:
        seen = {(r["seed"], r["company"], r["method"]) for r in self.results["rows"]}
        self.assertEqual(seen, {(s, c, m) for s in (0, 1) for c in COMPANIES.values() for m in METHODS})
        self.assertEqual(json.loads((self.out / "results.json").read_text())["verdict"], self.results["verdict"])

    def test_each_company_process_read_only_its_own_photos(self) -> None:
        pids = set()
        for company in COMPANIES.values():
            own = self.out / "data" / "seed0" / "sites" / company
            access = json.loads((own / "access.json").read_text())
            pids.add(access["pid"])
            names = {Path(p).name for p in access["opened"]}
            self.assertLessEqual({"train_x.npy", "train_y.npy", "val_x.npy", "val_y.npy"}, names)
            for path in access["opened"]:
                self.assertTrue(Path(path).is_relative_to(own.resolve()), path)
        self.assertEqual(len(pids), 3)

    def test_each_company_config_names_only_its_own_folder(self) -> None:
        for company in COMPANIES.values():
            (config,) = (self.out / "sim" / "seed0").glob(f"fedavg/{company}/**/config_fed_client.json")
            text = config.read_text()
            self.assertIn(f"/sites/{company} ", text)
            self.assertNotIn("/exam", text)
            for other in set(COMPANIES.values()) - {company}:
                self.assertNotIn(f"/sites/{other}", text)

    def test_server_selects_on_validation_ap_and_starts_from_the_seed(self) -> None:
        (config,) = (self.out / "sim" / "seed0").glob("fedavg/server/**/config_fed_server.json")
        self.assertIn('"val_ap"', config.read_text())
        logs = "".join(p.read_text() for p in (self.out / "sim" / "seed0").glob("fedavg/server/**/log*.txt"))
        self.assertIn("new best validation metric", logs)
        start = torch.load(self.out / "sim" / "seed0" / "start.pt", weights_only=True)
        for name, value in new_model(0).state_dict().items():
            self.assertTrue(torch.equal(start[name], value))

    def test_federated_training_changed_the_model(self) -> None:
        (path,) = (self.out / "sim" / "seed0").glob("fedavg/server/**/best_FL_global_model.pt")
        saved = torch.load(path, weights_only=True)
        model = CrackNet()
        model.load_state_dict(saved.get("model", saved))
        x = np.load(self.out / "data" / "seed0" / "exam" / "deck" / "exam_x.npy")
        self.assertFalse(np.allclose(predict(model, x), predict(new_model(0), x)))

    def test_training_works_without_any_exam_file(self) -> None:
        """Training and choosing the best epoch cannot depend on the exam, because it is not there."""
        with tempfile.TemporaryDirectory() as folder:
            seed_dir = Path(folder) / "data" / "seed0"
            shutil.copytree(self.out / "data" / "seed0" / "sites", seed_dir / "sites")
            for method in METHODS:
                with self.subTest(method=method):
                    models = train(method, seed_dir, Path(folder) / "sim", 0, 1)
                    self.assertEqual(set(models), set(COMPANIES.values()))

    def test_merging_weights_companies_by_training_photos(self) -> None:
        (path,) = (self.out / "sim" / "seed0").glob("fedavg/server/**/round_metrics.jsonl")
        rounds = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual(len(rounds), EPOCHS + 1)
        for one in rounds:
            weights = {site["name"]: site["weight"] for site in one["sites"]}
            self.assertEqual(weights, {"deck": 48, "wall": 48, "pavement": 72})
