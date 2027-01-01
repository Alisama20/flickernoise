"""The jumps of single traps over any other noise, and how much small transistors differ."""

from itertools import product

import numpy as np
import pytest

from flickernoise import (
    Transistor,
    _chain,
    find_jumps,
    noise_signal,
    random_devices,
    telegraph_signal,
)

RATE, DURATION = 5000.0, 6.0


def flicker(seed, exponent=1.0, level=0.25):
    return noise_signal(lambda f: level / f**exponent + 1e-3 * level, DURATION, RATE, seed)


def jump(step, capture, emission, seed):
    return telegraph_signal(step, capture, emission, DURATION, RATE, seed)


def test_sum_over_all_the_paths():
    random = np.random.default_rng(1)
    signal, level, start = random.normal(size=7), np.array([0.5, -1.5]), np.array([0.3, 0.7])
    move = np.array([[0.8, 0.2], [0.4, 0.6]])
    poles, gain, power = np.array([0.9, 0.2]), np.array([0.3, -0.1]), 0.7
    total, full = 0.0, np.zeros((7, 2))
    for path in product((0, 1), repeat=7):
        chance, last, memory = 1.0, start, np.zeros(2)
        for k, state in enumerate(path):
            chance *= (last @ move)[state] if k == 0 else last[state]
            new = signal[k] - level[state] - memory.sum()
            chance *= np.exp(-(new**2) / (2 * power)) / np.sqrt(2 * np.pi * power)
            memory, last = poles * memory + gain * new, move[state]
        total += chance
        full[np.arange(7), path] += chance
    # With a memory as long as the signal nothing is joined, and the result is exact.
    out, shares = np.zeros(1), np.zeros((8, 2**7, 2), np.float32)
    _chain.follow(signal, move, level, start, 7, 0.0, poles, gain, power, 7, out, shares)
    assert out[0] == pytest.approx(np.log(total), rel=1e-12)
    states = np.zeros((7, 2), np.float32)
    _chain.back(shares, 2, states)
    np.testing.assert_allclose(states, full / total, atol=1e-5)
    # With the memory of one point it is an approximation, and a good one.
    _chain.follow(signal, move, level, start, 1, 0.0, poles, gain, power, 7, out, shares[:0])
    assert out[0] == pytest.approx(np.log(total), abs=0.05)


def test_one_trap():
    noise, trap = flicker(1), jump(-6, 0.02, 0.006, 2)
    found = find_jumps(noise + trap + 50, RATE)
    (one,) = found.traps
    assert abs(one.step + 6) < 5 * one.step_error < 0.5
    assert abs(one.capture - 0.02) < 4 * one.capture_error < 0.02
    assert abs(one.emission - 0.006) < 4 * one.emission_error < 0.006
    assert one.occupancy == pytest.approx(0.006 / 0.026, abs=0.08)
    assert one.energy(300) == pytest.approx(0.02585 * np.log(one.capture / one.emission), rel=1e-3)
    assert one.lorentzian.corner == pytest.approx(
        (1 / one.capture + 1 / one.emission) / (2 * np.pi)
    )
    assert found.full.shape == (1, len(noise))
    assert np.mean(np.round(found.full[0]) == (trap < -3)) > 0.995
    assert np.std(found.rest - noise) < 0.15 * np.std(trap)
    assert np.mean(found.jumps) == pytest.approx(np.mean(trap), rel=0.05)
    assert found.gains[0] > 100 * found.needed > 100 * found.gains[1]
    assert "trap 1: step -" in str(found)
    other = found.background(segment=0.5)
    assert other.flicker.exponent == pytest.approx(1, abs=0.1)


def test_noise_without_traps():
    found = find_jumps(flicker(3, exponent=1.2), RATE)
    assert found.traps == ()
    assert found.full.shape == (0, round(RATE * DURATION))
    assert not found.jumps.any()
    assert str(found) == "no single trap: the noise has no clear jumps"


def test_two_traps_in_two_signals():
    steps = (-7.0, -4.0)
    rows = [
        flicker(seed) + jump(-7, 0.03, 0.01, seed + 10) + jump(-4, 0.004, 0.006, seed + 20)
        for seed in (1, 2)
    ]
    found = find_jumps(rows, RATE, most=2)
    assert [one.step for one in found.traps] == pytest.approx(steps, abs=0.3)
    assert [one.capture for one in found.traps] == pytest.approx([0.03, 0.004], rel=0.35)
    assert found.full.shape == (2, 2, round(RATE * DURATION))
    assert found.rest.shape == (2, round(RATE * DURATION))
    assert found.background(segment=0.5).spectrum.averages > 20


def test_signal_in_pieces(monkeypatch):
    from flickernoise import jumps

    monkeypatch.setattr(jumps, "PIECE", 11_000)
    trap = jump(-6, 0.02, 0.006, 2)[:-1]  # three pieces, and two points that fill none
    found = find_jumps(flicker(1)[:-1] + trap, RATE, traps=1)
    assert found.full.shape == (1, len(trap))
    assert np.mean(np.round(found.full[0]) == (trap < -3)) > 0.995
    assert found.traps[0].step == pytest.approx(-6, abs=0.3)


def test_trap_that_is_too_fast():
    with pytest.warns(UserWarning, match="faster than 3 points"):
        find_jumps(flicker(1) + jump(-8, 0.01, 0.0003, 2), RATE, traps=1)


@pytest.mark.parametrize(
    ("signal", "options", "message"),
    [
        (np.zeros(100), {}, "2000 points"),
        (np.zeros((2, 2, 3000)), {}, "2000 points"),
        (np.full(3000, np.nan), {}, "not numbers"),
        (np.ones(3000), {}, "constant"),
        (np.ones(3000), {"rate": 0}, "rate"),
        (np.ones(3000), {"traps": -1}, "negative"),
    ],
)
def test_wrong_signals(signal, options, message):
    with pytest.raises(ValueError, match=message):
        find_jumps(signal, **{"rate": RATE, **options})


def test_random_devices():
    device = Transistor(width=0.1, length=0.03, oxide=1.5)
    assert device.electron == pytest.approx(2.32e-3, rel=1e-3)
    frequency = np.array([[10.0], [1000.0]])
    # The formula of the method, in volts squared for each hertz.
    formula = device.electron**2 * device.thermal * 1e18 * device.area / 1e8 / frequency
    equal = random_devices(device, 1e18, frequency, 100_000, uneven=False, seed=1)
    assert equal.shape == (100_000, 2, 1)
    np.testing.assert_allclose(equal.mean(0), formula, rtol=0.03)
    uneven = random_devices(device, 1e18, frequency, 100_000, seed=1)
    np.testing.assert_allclose(uneven.mean(0), 2 * formula, rtol=0.08)
    # Most devices have less noise than the mean, and the large ones are nearly equal.
    assert (equal < equal.mean(0)).mean() > 0.7
    large = Transistor(width=10, length=3, oxide=1.5)
    some = random_devices(large, 1e18, 10.0, 200, seed=1)
    assert some.shape == (200,)
    assert some.std() / some.mean() < 0.15


def test_wrong_devices():
    with pytest.raises(ValueError, match="positive"):
        random_devices(Transistor(1, 1, 5), 1e17, 0.0)
