import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from fedcrack import data
from fedcrack.data import DataError, Tile, scan_zip, source_photo, split_photos, write_split
from tests.fake import jpeg, write_zip


class ZipTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "fake.zip"
        write_zip(self.path, photos=3, tiles=3)

    def add(self, name: str | zipfile.ZipInfo, content: bytes = b"x") -> None:
        with zipfile.ZipFile(self.path, "a") as archive:
            archive.writestr(name, content)

    def test_reads_company_photo_and_label(self) -> None:
        tiles = scan_zip(self.path)
        self.assertEqual(len(tiles), 42)
        self.assertIn(Tile("W/CW/002-1.jpg", "wall", "002", True), tiles)
        self.assertIn(Tile("P/UP/003-3.jpg", "pavement", "003", False), tiles)

    def test_missing_zip_says_where_to_put_it(self) -> None:
        with self.assertRaisesRegex(DataError, "SDNET2018.zip"):
            scan_zip(self.path.with_name("absent.zip"))

    def test_unsafe_or_unknown_entries_stop_the_run(self) -> None:
        link = zipfile.ZipInfo("D/CD/9-9.jpg")
        link.external_attr = 0o120777 << 16
        entries = {
            "../9-9.jpg": "不安全",
            "/D/CD/9-9.jpg": "不安全",
            "D\\CD\\9-9.jpg": "不安全",
            link: "連結",
            "D/CW/9-9.jpg": "資料夾",
            "D/CD/photo9.jpg": "檔名",
            "D/UD/001-1.jpg": "重複",
        }
        original = self.path.read_bytes()
        for name, message in entries.items():
            with self.subTest(name=name):
                self.path.write_bytes(original)
                self.add(name)
                with self.assertRaisesRegex(DataError, message):
                    scan_zip(self.path)

    def test_oversized_file_is_refused_before_reading(self) -> None:
        self.add("D/CD/9-9.jpg", bytes(data.MAX_FILE_BYTES + 1))
        with self.assertRaisesRegex(DataError, "太大"):
            scan_zip(self.path)

    def test_wrong_image_size_stops(self) -> None:
        self.add("D/CD/9-9.jpg", jpeg(np.random.default_rng(0), True, size=128))
        with zipfile.ZipFile(self.path) as archive, self.assertRaisesRegex(DataError, "256x256"):
            data.read_images(archive, scan_zip(self.path))


class SplitTest(unittest.TestCase):
    def test_unknown_filename_is_not_guessed(self) -> None:
        self.assertEqual(source_photo("7001-115.jpg"), "7001")
        self.assertEqual(source_photo("7039-110_2.jpg"), "7039")
        for name in (
            "7001.jpg",
            "7001_115.jpg",
            "a7001-115.jpg",
            "7001-115.png",
            "7001-115 (1).jpg",
            "7001-1-5.jpg",
            "7001-1_3.jpg",
        ):
            with self.subTest(name=name), self.assertRaises(DataError):
                source_photo(name)

    def test_no_photo_is_in_two_parts(self) -> None:
        tiles = [Tile(f"{p}-{i}", "deck", str(p), i < 5) for p in range(20) for i in range(30)]
        with tempfile.TemporaryDirectory() as folder:
            for seed in range(3):
                out = Path(folder) / str(seed)
                write_split(tiles, np.zeros((len(tiles), 1, 1), np.uint8), "deck", seed, out)
                parts = [np.load(data.part_folder(out, "deck", part) / f"{part}_photo.npy") for part in data.PARTS]
                self.assertEqual([len(set(p)) for p in parts], [12, 4, 4])
                self.assertEqual(len(set(np.concatenate(parts))), 20)
                self.assertEqual(sum(map(len, parts)), len(tiles))

    def test_seed_changes_the_split_and_repeats_exactly(self) -> None:
        photos = {str(i) for i in range(20)}
        self.assertEqual(split_photos(photos, 1, "deck"), split_photos(photos, 1, "deck"))
        self.assertNotEqual(split_photos(photos, 1, "deck"), split_photos(photos, 2, "deck"))

    def test_part_without_cracks_stops(self) -> None:
        tiles = [Tile(f"{p}-{i}", "deck", str(p), p == 0 and i == 0) for p in range(5) for i in range(3)]
        with tempfile.TemporaryDirectory() as folder, self.assertRaisesRegex(DataError, "兩類"):
            write_split(tiles, np.zeros((15, 1, 1), np.uint8), "deck", 0, Path(folder))
