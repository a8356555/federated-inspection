"""python -m fedcrack: zip in, results out."""

import sys
from pathlib import Path

from fedcrack.data import DataError
from fedcrack.experiment import run

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    try:
        run(ROOT / "data" / "sdnet2018" / "SDNET2018.zip", ROOT / "work")
    except DataError as error:
        sys.exit(f"停止：{error}")
