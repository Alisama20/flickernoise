"""How much 24 equal transistors of 28 nm differ, against transistors with random traps.

Their noise at each frequency changes by more than 100 times from one to another. The same density
of traps for all of them has to explain it. It does for 21 of them. The other three have a trap that
stops more than 3 % of the current, and no simulated transistor has one like these. Two numbers are
fitted to the 24: this density, and the change of the current with the gate, that was not measured
at this voltage.

The data are from M. Apro and A. Michalowska-Forsyth, https://doi.org/10.3217/s5gpv-pb264,
with the license CC BY 4.0. They are PMOS of 100 x 30 nm with -0.7 V at the gate and -50 mV at the
drain. The power is divided by 1.57, as in ``published_jumps.py``.
"""

from pathlib import Path

import numpy as np

import flickernoise as fn

OXIDE = 1.3  # nm of silicon oxide with the same capacitance, usual in this technology
DENSITY = np.geomspace(1e17, 3e19, 26)
SLOPE = np.geomspace(0.5, 15, 31)  # change of ln(current) with the gate, in 1/V
COUNT = 4000


def measured() -> tuple[np.ndarray, np.ndarray]:
    """Return the frequencies, and the noise of each transistor over its current squared."""
    data = np.load(Path(__file__).parent / "small_transistors.npz")
    bands, table = data["small_bands"], data["small"]
    return np.sqrt(bands[1:] * bands[:-1]), table[:, 3:] / 1.57 / table[:, 2:3] ** 2


def distance(some: np.ndarray, many: np.ndarray) -> float:
    """Return the largest difference between the two distributions, of Kolmogorov and Smirnov."""
    some, many = np.sort(some), np.sort(many)
    place = np.searchsorted(many, some) / len(many)
    steps = np.arange(len(some) + 1) / len(some)
    return float(max((steps[1:] - place).max(), (place - steps[:-1]).max()))


def explain(frequency: np.ndarray, noise: np.ndarray, uneven: bool) -> tuple[float, float, float]:
    """Find the density of traps and the slope. Return them with the mean distance."""
    device = fn.Transistor(width=0.1, length=0.03, oxide=OXIDE)
    best = (np.inf, 0.0, 0.0)
    for density in DENSITY:
        many = fn.random_devices(device, density, frequency, COUNT, uneven=uneven, seed=1)
        for slope in SLOPE:
            far = np.mean([distance(*one) for one in zip(noise.T, slope**2 * many.T, strict=True)])
            best = min(best, (float(far), float(density), float(slope)))
    return best


def main() -> None:
    frequency, noise = measured()
    print("frequency (Hz)   measured: 90 % / 10 %   mean / median")
    for k in range(1, len(frequency), 4):
        low, middle, high = np.percentile(noise[:, k], [10, 50, 90])
        print(f"{frequency[k]:8.0f}{high / low:18.0f}{noise[:, k].mean() / middle:16.1f}")
    limit = 1.36 / np.sqrt(len(noise))
    slopes = []
    for uneven in (True, False):
        far, density, slope = explain(frequency[::3], noise[:, ::3], uneven)
        print(
            f"{'exponential' if uneven else 'equal'} steps: {density:.1e} traps/(cm3 eV), "
            f"{slope:.1f} 1/V, distance {far:.2f} (different above {limit:.2f})"
        )
        assert far < limit
        slopes.append(slope)
    # The noise of one trap is largest at its corner: step**2 / (4 pi f), if it is full half of the
    # time. So this is the smallest step that can give the noise.
    step = np.sqrt(4 * np.pi * (frequency * noise).max(1))
    print("smallest step of the noisiest four (%):", np.round(100 * np.sort(step)[:-5:-1], 1))
    device = fn.Transistor(width=0.1, length=0.03, oxide=OXIDE)
    print(f"mean step of the fit: {100 * slopes[0] * device.electron:.2f} %")


if __name__ == "__main__":
    main()
