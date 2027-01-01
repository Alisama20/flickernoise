"""The jumps of two transistors of 28 nm, before and after a dose of radiation.

The traps are found in a signal of 0.25 s. Then they have to give the spectrum of the same
transistor, that was measured apart with another 100 s. Nothing is fitted to this spectrum.

The data are from M. Apro and A. Michalowska-Forsyth, https://doi.org/10.3217/s5gpv-pb264,
with the license CC BY 4.0. ``small_transistors.npz`` has a small part of them: one point each
2.5 us in units of 0.1 nA, and the spectra as means of 8 bands in each decade, without the peaks.

The published spectra are 1.57 times above the ones of the signals of the same file, in the four
cases and at all the frequencies. It has to be a constant of their analysis: a window of Blackman
and Harris without its correction and a mean of amplitudes give 1.57. Here they are divided by it.
"""

from pathlib import Path

import numpy as np

import flickernoise as fn

RATE = 4e5
UNITS = 1.57
NAMES = {
    "nmos_before": "NMOS",
    "nmos_after": "NMOS, after 1 Grad",
    "pmos_before": "PMOS",
    "pmos_after": "PMOS, after 1 Grad",
}


def measured() -> dict[str, np.ndarray]:
    """Return the measurements."""
    data = dict(np.load(Path(__file__).parent / "small_transistors.npz"))
    return data | {name: data[name] / UNITS for name in data if name.endswith("_power")}


def analyse(data: dict[str, np.ndarray], name: str) -> tuple[fn.Jumps, np.ndarray, np.ndarray]:
    """Return what the jumps say, and the spectrum from them at the measured frequencies."""
    signal = (data[name] + float(data[f"{name}_mean"])) * 1e-10  # A
    found = fn.find_jumps(signal, RATE, most=2)  # the largest ones, to be fast
    bands = data["bands"]
    frequency = np.sqrt(bands[1:] * bands[:-1])
    rest = found.background(segment=0.05)
    traps = sum((one.lorentzian(frequency) for one in found.traps), np.zeros(len(frequency)))
    return found, traps, traps + rest(frequency)


def main() -> None:
    data = measured()
    far = []
    for name, title in NAMES.items():
        found, traps, total = analyse(data, name)
        print(f"{title}:\n{found}")
        bands, power = data["bands"], data[f"{name}_power"]
        frequency = np.sqrt(bands[1:] * bands[:-1])
        # The signal is too short below 50 Hz, and its points are too long above 50 kHz.
        good = (frequency > 50) & (frequency < 5e4)
        ratio = total[good] / power[good]
        most = np.argmax(traps * good / power)
        far.append(np.abs(np.log(ratio)).mean())
        print(
            f"spectrum from the jumps / measured: {np.exp(np.log(ratio).mean()):.2f} on average, "
            f"from {ratio.min():.2f} to {ratio.max():.2f}. "
            f"The traps are {100 * (traps / power)[most]:.0f} % of it at {frequency[most]:.0f} Hz\n"
        )
    print(f"mean difference of the four: {100 * np.mean(far):.0f} %")
    assert np.mean(far) < 0.12


if __name__ == "__main__":
    main()
