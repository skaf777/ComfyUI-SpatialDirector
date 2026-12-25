"""Single-device JiT DMD rollout, adapted from Tencent JiT-World (Apache-2.0).

Derived from renderer/dmd/recording_dmd.py and SolarWM torch_flow.py at
revision 5a357f2. Modified to accept a local velocity callable and generator.
See JiT-World-LICENSE.txt.
"""
import torch


def shifted_times(device, steps=4, shift=3.0):
    if type(steps) is not int or steps < 1 or shift <= 0:
        raise ValueError('Invalid JiT DMD schedule')
    # Match the upstream CPU float32 grid before transferring it to the device.
    sigma = torch.linspace(1., 0., steps + 1, dtype=torch.float32)
    sigma = shift * sigma / (1. + (shift - 1.) * sigma)
    return 1. - torch.unique_consecutive(sigma).to(device=device)[:-1]


def rollout(velocity, shape, device, generator, *, steps=4, shift=3.0, exit_index=None):
    """Return the predicted clean block, noisy input, and exit timestep."""
    if exit_index is None:
        exit_index = steps - 1
    if not 0 <= exit_index < steps:
        raise ValueError('JiT DMD exit is outside the schedule')
    times = shifted_times(device, steps, shift)
    z = torch.randn(shape, device=device, dtype=torch.float32, generator=generator)
    for index, t in enumerate(times):
        with torch.autocast(z.device.type, dtype=torch.bfloat16, enabled=z.device.type == 'cuda'):
            v = velocity(z, t, torch.ones_like(t)).float()
        clean = z + (1. - t) * v
        if index == exit_index:
            return clean.detach().clone(), z.detach().clone(), t.detach().clone()
        if index + 1 < len(times):
            noise = torch.randn(shape, device=device, dtype=torch.float32, generator=generator)
            next_time = times[index + 1]
            z = next_time * clean + (1. - next_time) * noise
    raise RuntimeError('JiT DMD schedule did not reach the requested exit')


def rollout_with_retry(velocity, fallback, shape, device, generator, clear_memory):
    state = generator.get_state()
    try:
        return rollout(velocity, shape, device, generator), False
    except torch.cuda.OutOfMemoryError:
        pass
    clear_memory()
    generator.set_state(state)
    return rollout(fallback, shape, device, generator), True
