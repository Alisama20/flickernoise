"""The jumps of one trap in a transistor of 28 nm, and why no two of them have the same noise."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import flickernoise as fn

HERE = Path(__file__).parent.parent
IMAGES = HERE / "docs" / "images"
sys.path.insert(0, str(HERE / "benchmarks"))
import published_jumps  # noqa: E402
import small_transistors  # noqa: E402

BLUE, ORANGE, GREEN, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "0.6"


def jumps() -> None:
    """Draw one signal with its jumps, and the spectra before and after the radiation."""
    data = published_jumps.measured()
    fig, (left, center, right) = plt.subplots(
        1, 3, figsize=(12, 3.7), layout="constrained", width_ratios=(1.35, 1, 1)
    )
    bands = data["bands"]
    frequency = np.sqrt(bands[1:] * bands[:-1])
    for axes, name, title in (
        (center, "nmos_before", "before the radiation"),
        (right, "nmos_after", "after 1 Grad"),
    ):
        found, traps, total = published_jumps.analyse(data, name)
        print(f"{title}:\n{found}\n{found.background(segment=0.05)}\n")
        if name == "nmos_before":
            part = slice(0, 1500)
            time = np.arange(1500) / found.rate * 1e3
            signal = (found.rest + found.full.T @ [one.step for one in found.traps])[part] * 1e6
            level = np.median(found.rest[part]) * 1e6
            left.plot(time, signal, color=GRAY, lw=0.8, label="measured [8]")
            left.step(time, level + found.jumps[part] * 1e6, color=BLUE, lw=1.5, label="the jumps")
            left.set(xlabel="time (ms)", ylabel="current, without its mean (µA)", xlim=(0, 3))
            left.legend(frameon=False, loc="upper right", ncols=2, bbox_to_anchor=(1, 1.1))
        used = (frequency > 50) & (frequency < 5e4)
        axes.loglog(frequency, data[f"{name}_power"], "o", color=GRAY, ms=5, label="measured apart")
        axes.loglog(frequency[used], total[used], color=BLUE, lw=2, label="from the signal in time")
        axes.loglog(frequency[used], traps[used], color=ORANGE, lw=1.6, ls="--", label="its traps")
        axes.set(xlabel="frequency (Hz)", title=title, ylim=(1e-21, 2e-17))
    center.set_ylabel("noise of the current (A²/Hz)")
    center.legend(frameon=False, fontsize=9, loc="lower left")
    fig.savefig(IMAGES / "jumps.png", dpi=170)


def spread() -> None:
    """Draw the noise of equal transistors, measured and with random traps."""
    frequency, noise = small_transistors.measured()
    _, density, slope = small_transistors.explain(frequency[::3], noise[:, ::3], uneven=True)
    small = fn.Transistor(width=0.1, length=0.03, oxide=small_transistors.OXIDE)
    fig, (left, center, right) = plt.subplots(1, 3, figsize=(12, 3.7), layout="constrained")
    left.loglog(frequency, (noise * frequency).T, color=GRAY, lw=1)
    left.loglog(frequency, (noise * frequency).mean(0), color=ORANGE, lw=2.5, label="their mean")
    left.loglog(
        frequency, np.median(noise * frequency, 0), color=BLUE, lw=2.5, label="their median"
    )
    left.set(xlabel="frequency (Hz)", ylabel="$f\\,S_I/I^2$ of each transistor", ylim=(5e-8, 2e-3))
    left.legend(frameon=False, loc="upper right", ncols=2)

    at = 9  # near 1 kHz
    many = slope**2 * fn.random_devices(small, density, frequency[at], 20_000, seed=2)
    for values, color, name in (
        (noise[:, at], GRAY, "24 measured [8]"),
        (many, BLUE, "random traps"),
    ):
        center.step(
            np.sort(values) * frequency[at],
            100 * (np.arange(len(values)) + 0.5) / len(values),
            color=color,
            lw=2,
            label=name,
        )
    center.set(
        xscale="log",
        xlim=(1e-8, 1e-3),
        xlabel=f"$f\\,S_I/I^2$ at {frequency[at] / 1e3:.1f} kHz",
        ylabel="transistors with less noise (%)",
    )
    center.legend(frameon=False, loc="lower right")

    sizes = np.geomspace(1, 1000, 13)
    parts = []
    for size in sizes:
        side = np.sqrt(size)
        device = fn.Transistor(0.1 * side, 0.03 * side, small_transistors.OXIDE)
        some = fn.random_devices(device, density, frequency[at], 4000, seed=3)
        parts.append(np.percentile(some, [10, 50, 90]) / some.mean())
    low, middle, high = np.transpose(parts)
    area = sizes * small.area * 1e8  # um2
    right.fill_between(
        area, low, high, color=BLUE, alpha=0.2, lw=0, label="80 % of the transistors"
    )
    right.loglog(area, middle, color=BLUE, lw=2, label="median")
    right.axhline(1, color=ORANGE, lw=1.6, ls="--", label="mean")
    right.set(xlabel="area of the channel (µm²)", ylabel="noise / mean noise", ylim=(1e-3, 10))
    right.legend(frameon=False, loc="lower right")
    for size, one in zip(area, high / low, strict=True):
        print(f"{size:8.3f} um2: the noise of 80 % of the transistors is within {one:.1f} times")
    fig.savefig(IMAGES / "small_transistors.png", dpi=170)


def main() -> None:
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    IMAGES.mkdir(parents=True, exist_ok=True)
    jumps()
    spread()


if __name__ == "__main__":
    main()
