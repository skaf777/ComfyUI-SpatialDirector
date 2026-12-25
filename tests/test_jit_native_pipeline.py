import unittest
from types import SimpleNamespace

import torch

from spatial_director.jit_native_pipeline import fit_av, generate


class TestPipelineBoundaries(unittest.TestCase):
    def test_refit_removes_previous_letterbox(self):
        frames = torch.zeros((1, 480, 832, 3))
        frames[:, 6:474] = 1
        out = fit_av(frames, (640, 360), 864, 480)
        self.assertEqual(tuple(out.shape), (1, 480, 864, 3))
        self.assertTrue(torch.all(out[:, :, :5] == 0))
        self.assertTrue(torch.all(out[:, :, 6:858] == 1))
        self.assertTrue(torch.all(out[:, :, 859:] == 0))
        self.assertIs(fit_av(frames, (640, 360), 832, 480), frames)

    def test_rejects_patched_base(self):
        with self.assertRaisesRegex(ValueError, 'unpatched'):
            generate(None, SimpleNamespace(patches={'test': True}, injections={}),
                     None, None, None, None, '')


if __name__ == '__main__':
    unittest.main()
