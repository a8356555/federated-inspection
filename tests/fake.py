"""Program-drawn pictures for tests. Scores on them say nothing about real concrete."""

import io
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image


def jpeg(rng: np.random.Generator, cracked: bool, size: int = 256) -> bytes:
    pixels = rng.normal(150, 12, (size, size))
    if cracked:
        column = int(rng.integers(40, size - 40))
        pixels[:, column : column + 8] -= 90
    buffer = io.BytesIO()
    Image.fromarray(pixels.clip(0, 255).astype(np.uint8)).convert("RGB").save(buffer, "JPEG")
    return buffer.getvalue()


def write_zip(path: Path, photos: int = 10, tiles: int = 8) -> None:
    """Every fake photo gives two cracked tiles; the rest are plain. Pavement gets 5 extra photos."""
    rng = np.random.default_rng(0)
    with zipfile.ZipFile(path, "w") as archive:
        for letter in "DWP":
            for photo in range(photos + 5 * (letter == "P")):
                for tile in range(tiles):
                    kind = "C" if tile < 2 else "U"
                    archive.writestr(f"{letter}/{kind}{letter}/{photo + 1:03}-{tile + 1}.jpg", jpeg(rng, kind == "C"))
