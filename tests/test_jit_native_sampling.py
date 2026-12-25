import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'spatial_director'))
import jit_native_sampling as jit


class TestDMD(unittest.TestCase):
    def test_schedule_and_rng(self):
        times = jit.shifted_times('cpu')
        torch.testing.assert_close(times, torch.tensor([0., .1, .25, .5]), rtol=2e-6, atol=2e-7)
        actual_generator = torch.Generator().manual_seed(42)
        expected_generator = torch.Generator().manual_seed(42)
        seen = []

        def velocity(z, t, endpoint):
            seen.append((t.item(), endpoint.item()))
            return z * .25 + t

        clean, noisy, t = jit.rollout(velocity, (2, 3), 'cpu', actual_generator)
        z = torch.randn((2, 3), generator=expected_generator)
        for i, time in enumerate(times):
            expected = z + (1 - time) * (z * .25 + time)
            if i < 3:
                z = times[i+1] * expected + (1 - times[i+1]) * torch.randn((2, 3), generator=expected_generator)
        torch.testing.assert_close(clean, expected, rtol=0, atol=0)
        torch.testing.assert_close(noisy, z, rtol=0, atol=0)
        self.assertEqual(t, times[-1])
        self.assertEqual(len(seen), 4)
        self.assertTrue(all(endpoint == 1 for _, endpoint in seen))
        self.assertTrue(torch.equal(actual_generator.get_state(), expected_generator.get_state()))

    def test_exit_validation(self):
        with self.assertRaises(ValueError):
            jit.rollout(lambda z, t, r: z, (1,), 'cpu', torch.Generator(), exit_index=4)

    def test_oom_retry_restores_rng(self):
        rng = torch.Generator().manual_seed(42)
        reference = torch.Generator().manual_seed(42)
        calls = []
        def fail(z, t, r):
            calls.append('fail')
            raise torch.cuda.OutOfMemoryError('simulated')
        def fallback(z, t, r):
            calls.append('fallback')
            return z * .25 + t
        result, retried = jit.rollout_with_retry(fail, fallback, (2, 3), 'cpu', rng,
                                                lambda: calls.append('clear'))
        expected = jit.rollout(lambda z, t, r: z * .25 + t, (2, 3), 'cpu', reference)
        self.assertTrue(retried)
        self.assertEqual(calls, ['fail', 'clear'] + ['fallback'] * 4)
        for actual, ref in zip(result, expected):
            torch.testing.assert_close(actual, ref, rtol=0, atol=0)
        self.assertTrue(torch.equal(rng.get_state(), reference.get_state()))


if __name__ == '__main__':
    unittest.main()
