"""Hide traps in many kinds of noise, and see what the search finds.

Each signal has 50000 points of a noise with an exponent from 0.8 to 1.5 and some white noise. The
steps are from 1 to 4 times the deviation of this noise, and the times from 10 to 600 points.

It compares with the usual hidden Markov chain, that takes the noise as white. With a number, as
``known_jumps.py 84``, it uses more signals.
"""

import sys
from itertools import permutations

import numpy as np

import flickernoise as fn
from flickernoise import _chain

RATE, DURATION = 1e4, 5.0


def signal(traps: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return a signal, and the step and the times of its traps."""
    random = np.random.default_rng([traps, seed])
    exponent, white = random.uniform(0.8, 1.5), 10 ** random.uniform(-5, -3)
    total = fn.noise_signal(lambda f: 1 / f**exponent + white, DURATION, RATE, random)
    size, real = total.std(), []
    for _ in range(traps):
        step = -size * random.uniform(1, 4)
        capture, emission = 10 ** random.uniform(-3, -1.2, 2)
        real.append((step, capture, emission))
        total = total + fn.telegraph_signal(step, capture, emission, DURATION, RATE, random)
    return total, np.array(real).reshape(-1, 3)


def white_chain(values: np.ndarray) -> float:
    """Return how much a trap improves a signal if its noise is taken as white."""
    values = (values - values.mean()) / values.std()
    nothing, out = np.zeros((0, 1, 1), np.float32), np.zeros(1)
    alone = -0.5 * len(values) * (np.log(2 * np.pi) + 1)
    best = -np.inf
    for step in (1.0, 1.5, 2.0):
        for time in (10, 100, 1000):
            move = np.full((2, 2), 0.5 / time)
            np.fill_diagonal(move, 1 - 0.5 / time)
            level, half = np.array([0.5, -0.5]) * step, np.full(2, 0.5)
            power = 1 - step**2 / 4 if step < 2 else 0.1
            _chain.follow(
                values, move, level, half, 1, 0.0, np.zeros(1), np.zeros(1), power, len(values),
                out, nothing,
            )  # fmt: skip
            best = max(best, out[0])
    return float(best - alone)


def main(count: int = 8) -> None:
    usual = [white_chain(signal(0, seed)[0]) for seed in range(count)]
    needed = 2 * np.log(RATE * DURATION)  # the criterion of Bayes for four more numbers
    print(f"noise without traps, {count} signals:")
    print(f"  a chain with white noise finds a trap in {np.sum(np.array(usual) > needed)}")
    found = [fn.find_jumps(signal(0, seed)[0], RATE).traps for seed in range(count)]
    print(f"  find_jumps finds a trap in {sum(len(one) > 0 for one in found)}")
    for traps in (1, 2):
        far, right = [], 0
        for seed in range(count // traps):
            values, real = signal(traps, seed)
            got = fn.find_jumps(values, RATE).traps
            if len(got) != traps:
                continue
            right += 1
            values = np.array([(one.step, one.capture, one.emission) for one in got])
            errors = np.array([(one.step_error, one.capture_error, one.emission_error)
                               for one in got])  # fmt: skip
            ways = [np.log(values[list(one)] / real) / np.abs(errors / values)[list(one)]
                    for one in permutations(range(traps))]  # fmt: skip
            far.append(min(ways, key=lambda one: np.sum(one**2)))
        far = np.abs(np.concatenate(far))
        print(
            f"{traps} trap{'s' * (traps > 1)}, {count // traps} signals: the right number in "
            f"{right}. The real values are inside the error {100 * np.mean(far < 1):.0f} % of the "
            f"times (68 % is right), and inside two errors {100 * np.mean(far < 2):.0f} % (95 %)"
        )
        assert right >= 0.8 * (count // traps)


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
