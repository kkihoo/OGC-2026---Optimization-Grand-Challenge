from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class RepositoryIntegrityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = json.loads(
            (ROOT / "artifacts/submission_OGC_NEXUS_V4.manifest.json").read_text()
        )
        cls.source_map = json.loads(
            (ROOT / "artifacts/source-map.json").read_text()
        )

    def test_original_manifest_is_complete(self) -> None:
        self.assertEqual(
            self.manifest["archive_sha256"],
            "d87f9fe1b4daf6c011d98924750c5c32cbfc1d31af20d7759f555c759170114f",
        )
        self.assertEqual(self.manifest["file_count"], 51)
        self.assertEqual(self.manifest["python_file_count"], 47)
        self.assertEqual(self.manifest["native_file_count"], 4)
        self.assertEqual(len(self.manifest["member_sha256"]), 51)

    def test_source_map_covers_every_submitted_member(self) -> None:
        mapped = set(self.source_map["path_map"]) | set(self.source_map["binary_map"])
        self.assertEqual(mapped, set(self.manifest["member_sha256"]))
        for targets in self.source_map["path_map"].values():
            for target in targets:
                self.assertTrue((ROOT / target).is_file(), target)

    def test_native_binaries_match_submitted_members(self) -> None:
        for original, clean in self.source_map["binary_map"].items():
            digest = hashlib.sha256((ROOT / clean).read_bytes()).hexdigest()
            self.assertEqual(digest, self.manifest["member_sha256"][original])

    def test_no_historical_wrapper_or_cache_files_remain(self) -> None:
        self.assertFalse(list(ROOT.glob("myalgorithm_*_lab.py")))
        self.assertFalse(list((ROOT / "src").rglob("__pycache__")))


if __name__ == "__main__":
    unittest.main()
