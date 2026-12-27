"""Read the SDNET2018 zip, check it, and split it by source photo."""

import io
import re
import stat
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

COMPANIES = {"D": "deck", "W": "wall", "P": "pavement"}
PARTS = ("train", "val", "exam")
TILE_SIZE = 256
IMAGE_SIZE = 128
MAX_FILES = 100_000
MAX_FILE_BYTES = 2_000_000
MAX_TOTAL_BYTES = 5_000_000_000
# One optional enclosing folder, then D/CD, D/UD, W/CW, ... (C = cracked, U = uncracked).
FOLDER = re.compile(r"(?:[^/]+/)?([DWP])/([CU])\1")
OS_JUNK = re.compile(r"(?:^|/)(?:__MACOSX/|\.DS_Store$|Thumbs\.db$)")


class DataError(Exception):
    """The input is not what the design assumes; a person has to look at it."""


@dataclass(frozen=True)
class Tile:
    member: str
    company: str
    photo: str
    cracked: bool


def source_photo(filename: str) -> str:
    """Return the id of the large photo a tile was cut from.

    "<photo>-<tile>.jpg", or "<photo>-<tile>_2.jpg" for 50 tiles; checked against the real zip.
    """
    match = re.fullmatch(r"([0-9]+)-([0-9]+)(?:_2)?\.jpg", filename)
    if match is None:
        raise DataError(f"不認得的檔名：{filename!r}。請確認格式後再改 source_photo()，不要猜。")
    return match[1]


def check_member(info: zipfile.ZipInfo) -> None:
    name = info.filename
    if name.startswith("/") or "\\" in name or ":" in name or ".." in name.split("/"):
        raise DataError(f"zip 裡有不安全的路徑：{name!r}")
    if stat.S_ISLNK(info.external_attr >> 16):
        raise DataError(f"zip 裡有連結檔：{name!r}")
    if info.file_size > MAX_FILE_BYTES:
        raise DataError(f"zip 裡的檔案太大：{name!r}（{info.file_size} bytes）")


def scan_zip(path: Path) -> list[Tile]:
    """Check every entry before any content is read. Nothing is ever extracted to disk."""
    if not path.is_file():
        raise DataError(f"找不到 {path}。請用瀏覽器從官方網站下載 SDNET2018.zip，放到這個位置再執行一次。")
    if not zipfile.is_zipfile(path):
        raise DataError(f"{path} 不是完整的 zip 檔，可能沒有下載完。")
    with zipfile.ZipFile(path) as archive:
        infos = archive.infolist()
    if len(infos) > MAX_FILES or sum(i.file_size for i in infos) > MAX_TOTAL_BYTES:
        raise DataError("zip 的檔案數或解壓後總大小超過上限。")
    tiles = []
    for info in infos:
        check_member(info)
        if info.is_dir() or OS_JUNK.search(info.filename):
            continue
        folder, _, filename = info.filename.rpartition("/")
        match = FOLDER.fullmatch(folder)
        if match is None:
            raise DataError(f"不認得的資料夾：{info.filename!r}")
        photo = source_photo(filename)
        tiles.append(Tile(info.filename, COMPANIES[match[1]], photo, match[2] == "C"))
    names = [(t.company, t.member.rpartition("/")[2]) for t in tiles]
    if len(set(names)) != len(names):
        raise DataError("同一家公司有重複的檔名（例如同時出現在有裂縫和沒裂縫的資料夾）。")
    missing = set(COMPANIES.values()) - {t.company for t in tiles}
    if missing:
        raise DataError(f"zip 裡缺少這些公司的照片：{sorted(missing)}")
    return tiles


def summary(tiles: list[Tile]) -> str:
    """The table a person compares with the dataset's description on the first run."""
    lines = ["公司      小圖   有裂縫  大照片  每張大照片的小圖數（最少/中位/最多）"]
    for company in COMPANIES.values():
        own = [t for t in tiles if t.company == company]
        counts = defaultdict(int)
        for t in own:
            counts[t.photo] += 1
        sizes = sorted(counts.values())
        cracked = sum(t.cracked for t in own) / len(own)
        lines.append(
            f"{company:9}{len(own):6}{cracked:8.1%}{len(sizes):8}  {sizes[0]}/{sizes[len(sizes) // 2]}/{sizes[-1]}"
        )
    return "\n".join(lines)


def read_images(archive: zipfile.ZipFile, tiles: list[Tile]) -> np.ndarray:
    """Decode tiles to grayscale IMAGE_SIZE x IMAGE_SIZE bytes, in the order of `tiles`."""
    images = np.empty((len(tiles), IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    for i, tile in enumerate(tiles):
        with Image.open(io.BytesIO(archive.read(tile.member)), formats=["JPEG"]) as image:
            if image.size != (TILE_SIZE, TILE_SIZE):
                raise DataError(f"{tile.member} 的大小是 {image.size}，不是 256x256。")
            images[i] = np.asarray(image.convert("L").reduce(TILE_SIZE // IMAGE_SIZE))
    return images


def split_photos(photos: set[str], seed: int, company: str) -> dict[str, str]:
    """Assign whole source photos to 60% train, 20% val, 20% exam."""
    if len(photos) < 3:
        raise DataError(f"{company} 只有 {len(photos)} 張大照片，沒辦法切成三組。")
    order = np.random.default_rng([seed, *company.encode()]).permutation(sorted(photos))
    held_out = max(1, round(len(order) * 0.2))
    parts = {str(p): "train" for p in order}
    parts.update({str(p): "exam" for p in order[:held_out]})
    parts.update({str(p): "val" for p in order[held_out : 2 * held_out]})
    return parts


def write_split(tiles: list[Tile], images: np.ndarray, company: str, seed: int, out: Path) -> None:
    """Write one company's arrays. The exam goes to a folder the company's client never gets."""
    assignment = split_photos({t.photo for t in tiles}, seed, company)
    labels = np.array([t.cracked for t in tiles])
    photos = np.array([t.photo for t in tiles])
    part_of = np.array([assignment[t.photo] for t in tiles])
    for part in PARTS:
        chosen = part_of == part
        if len(set(labels[chosen])) != 2:
            raise DataError(f"{company} 種子 {seed} 的 {part} 不是兩類照片都有，停下來。")
        folder = part_folder(out, company, part)
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / f"{part}_x.npy", images[chosen])
        np.save(folder / f"{part}_y.npy", labels[chosen])
        np.save(folder / f"{part}_photo.npy", photos[chosen])


def part_folder(seed_dir: Path, company: str, part: str) -> Path:
    return seed_dir / ("exam" if part == "exam" else "sites") / company


def load_part(folder: Path, part: str) -> tuple[np.ndarray, np.ndarray]:
    return np.load(folder / f"{part}_x.npy"), np.load(folder / f"{part}_y.npy")
