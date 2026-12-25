import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from spatial_director import jit_native_cache as cache


class TestCache(unittest.TestCase):
    def test_roundtrip_and_validation(self):
        with tempfile.TemporaryDirectory() as root, patch.object(cache.tempfile, 'gettempdir', return_value=root):
            path = Path(root) / 'model.safetensors'
            path.write_bytes(b'local-model')
            model = SimpleNamespace(cached_patcher_init=(None, (str(path), {})))
            key = cache.cache_key(model, ['shot', torch.tensor([1, 2])])
            rng = torch.Generator().manual_seed(7)
            before = rng.get_state()
            block = torch.randn((1, 24, 5, 30, 52), generator=rng)
            after = rng.get_state()
            self.assertTrue(cache.write(key, 0, before, [], block, after))
            saved = cache.read(key, 0, before, [])
            self.assertTrue(torch.equal(saved[0], block))
            self.assertTrue(torch.equal(saved[1], after))
            self.assertIsNone(cache.read(key, 0, after, []))
            self.assertIsNone(cache.read(key, 0, before, [1]))
            path.write_bytes(b'other-model')
            self.assertNotEqual(key, cache.cache_key(model, ['shot', torch.tensor([1, 2])]))
            cache._path(key, 0).write_bytes(b'broken')
            self.assertIsNone(cache.read(key, 0, before, []))

    def test_digest_frames_values(self):
        self.assertNotEqual(cache.digest(['a', 'bc']), cache.digest(['ab', 'c']))
        self.assertNotEqual(cache.digest(torch.tensor([1])), cache.digest(torch.tensor([2])))


if __name__ == '__main__':
    unittest.main()
