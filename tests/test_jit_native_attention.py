import os
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import scaled_dot_product_attention

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'spatial_director'))
import jit_native_attention as jit


class TestRegionalAttention(unittest.TestCase):
    def setUp(self):
        # Two blocks, overlapping boxes, an older reference, and padding.
        self.runs = [(0, 3, 0, 0, 0), (3, 5, 2, 0, 0), (5, 7, 5, -1, 0),
                     (7, 10, 0, 1, 0), (10, 13, 3, 1, 0), (13, 14, 4, 1, 0)]
        self.groups = np.array([-1, 0, 1, -1, -1, -1, -1, -1, 0, 1, -1, -1, -1, -2])
        self.regions = np.zeros((14, 2), dtype=bool)
        self.regions[[3, 10], 0] = True
        self.regions[[4, 11], 1] = True
        self.regions[12, :] = True

    def compare(self, device, dtype):
        plan = jit.build_plan(self.runs, self.groups, self.regions)
        mask = torch.zeros((14, 14), dtype=torch.bool, device=device)
        for queries, keys in plan[0]:
            mask[torch.as_tensor(queries, device=device)[:, None],
                 torch.as_tensor(keys, device=device)[None, :]] = True
        mask[13, 13] = True
        role = [r for start, stop, r, _, _ in self.runs for _ in range(stop - start)]
        block = [b for start, stop, _, b, _ in self.runs for _ in range(stop - start)]
        for qidx in range(13):
            for kidx in range(13):
                qr, kr, qb, kb = role[qidx], role[kidx], block[qidx], block[kidx]
                same = qb == kb
                time_ok = ((same and qr <= 1 and kr <= qr) or
                           (qr == 2 and ((same and kr <= 1) or (kr == 2 and kb <= qb))) or
                           (qr == 3 and ((same and kr <= 1) or
                                         (kr == 2 and qb - 5 <= kb < qb) or (same and kr == 3))) or
                           (kr == 5 and ((qr == 3 and kb < qb) or (qr == 5 and same))))
                a, b = self.groups[qidx], self.groups[kidx]
                region_ok = ((a < 0 and b < 0) or (a >= 0 and a == b) or
                             (a >= 0 and self.regions[kidx, a]) or
                             (b >= 0 and self.regions[qidx, b]))
                self.assertEqual(mask[qidx, kidx].item(), bool(time_ok and region_ok))
        self.assertFalse(mask[10, 9].item())
        self.assertTrue(mask[10, 8].item())
        self.assertTrue(mask[12, 8].item() and mask[12, 9].item())
        self.assertTrue(mask[10, 5].item())
        self.assertFalse(mask[3, 10].item())
        torch.manual_seed(42)
        q, k, v = [torch.randn((1, 14, 2, 128), device=device, dtype=dtype) for _ in range(3)]
        actual = jit.attention(q, k, v, jit.on_device(plan, device))
        if device == 'cuda':
            fallback = jit.bridge_streaming_kernel(q.transpose(1, 2), k.transpose(1, 2),
                                                    v.transpose(1, 2), jit.on_device(plan, device))
            torch.testing.assert_close(fallback.transpose(1, 2).float(), actual.float(), rtol=.02, atol=.02)
        expected = scaled_dot_product_attention(q.transpose(1, 2).float(),
                                               k.transpose(1, 2).float(),
                                               v.transpose(1, 2).float(), mask).transpose(1, 2)
        torch.testing.assert_close(actual.float(), expected, rtol=0.02 if dtype != torch.float32 else 2e-5,
                                   atol=0.02 if dtype != torch.float32 else 2e-6)
        torch.testing.assert_close(actual[:, 13], v[:, 13])

    def test_cpu(self):
        self.compare('cpu', torch.float32)

    @unittest.skipUnless(os.environ.get('JIT_TEST_CUDA') == '1', 'explicit isolated CUDA probe only')
    def test_cuda(self):
        self.assertIn('5090', torch.cuda.get_device_name(0))
        self.compare('cuda', torch.bfloat16)
        torch.manual_seed(7)
        q = torch.randn(1, 5, 137, 64, device='cuda', dtype=torch.bfloat16)
        k, v = [torch.randn(1, 5, 525, 64, device='cuda', dtype=torch.bfloat16) for _ in range(2)]
        actual = jit._streaming_attention(q, k, v)
        expected = scaled_dot_product_attention(q.float(), k.float(), v.float())
        torch.testing.assert_close(actual.float(), expected, rtol=0.02, atol=0.02)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            jit.build_plan(self.runs[:-1], self.groups, self.regions)
        groups = self.groups.copy()
        groups[0] = 2
        with self.assertRaises(ValueError):
            jit.build_plan(self.runs, groups, self.regions)

    @unittest.skipUnless(os.environ.get('JIT_TEST_CUDA') == '1', 'explicit isolated CUDA probe only')
    def test_picture_gain_cuda(self):
        from spatial_director.jit_h3_regions import extend_attention
        torch.manual_seed(19)
        values = [torch.randn((1, 5, 21, 128)) for _ in range(3)]
        region = torch.zeros((11, 9), dtype=torch.bool)
        region[:6, 1] = True
        region[4:, 3] = True
        rows = (10, 21, [(i, i + 1) for i in range(9)])
        expected = extend_attention(*values, rows, region, 1.25)
        actual = extend_attention(*[x.cuda().bfloat16() for x in values], rows, region, 1.25)
        torch.testing.assert_close(actual.float().cpu(), expected, rtol=.03, atol=.03)
        swapped = region.clone()
        swapped[:, 1], swapped[:, 3] = region[:, 3], region[:, 1]
        alternate = extend_attention(*[x.cuda().bfloat16() for x in values], rows, swapped, 1.25)
        self.assertGreater((actual.float() - alternate.float()).abs().max().item(), 1e-4)


if __name__ == '__main__':
    unittest.main()
