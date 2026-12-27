import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = """
import sys
from pathlib import Path
from fedcrack.client import guard_data
guard_data(Path(sys.argv[1]).resolve())
open(sys.argv[2]).close()
"""


class GuardTest(unittest.TestCase):
    def test_other_companies_and_exams_are_refused(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            seed = Path(folder) / "data" / "seed0"
            targets = {"sites/deck": True, "sites/wall": False, "exam/deck": False}
            for name in targets:
                (seed / name).mkdir(parents=True)
                (seed / name / "x").touch()
            for name, allowed in targets.items():
                # A separate process, because an audit hook cannot be removed again.
                command = [sys.executable, "-c", SCRIPT, str(seed / "sites/deck"), str(seed / name / "x")]
                done = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
                with self.subTest(name=name):
                    self.assertEqual(done.returncode == 0, allowed, done.stderr)
                    self.assertEqual("PermissionError" in done.stderr, not allowed)
