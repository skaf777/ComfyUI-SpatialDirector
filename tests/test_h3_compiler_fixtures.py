import hashlib
from pathlib import Path
import unittest

ROOT = Path(__file__).parent / 'fixtures' / 'h3'


class H3FixtureIntegrityTests(unittest.TestCase):
    def test_manifest(self):
        rows = (ROOT / 'FIXTURES_SHA256.txt').read_text(encoding='utf-8-sig').splitlines()
        self.assertEqual(len(rows), 15)
        for row in rows:
            digest, name = row.split(None, 1)
            with self.subTest(name=name):
                self.assertEqual(hashlib.sha256((ROOT / Path(name.strip()).name).read_bytes()).hexdigest(), digest)

    def test_d04_historical_prompt_is_not_semantic_input(self):
        self.assertNotEqual((ROOT / 'D04_failed_llm_prompt.txt').read_bytes(),
                            (ROOT / 'D04_semantic_input.txt').read_bytes())
