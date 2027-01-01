"""Find the single traps of a small device: the jumps of its current over the rest of its noise."""

from __future__ import annotations

import os
import warnings
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.signal import welch

from . import _chain
from .fitting import Fit, Lorentzian, fit
from .spectrum import Spectrum
from .transistor import BOLTZMANN

Array = NDArray[np.float64]
PIECE = 2**16  # points of each part of a long signal
SHORT = 2**17  # points of the first look for a trap
BLOCK = 200  # points that give one value of the slope of the likelihood
SEARCH = 15.0  # a new trap is looked for in many places, so luck has more chances
VISITS = 5  # a trap has to take an electron these times or more
FASTEST = 2.0  # points that a trap has to wait in each state, on average


@dataclass(frozen=True)
class SingleTrap:
    """One trap, seen from its jumps. The errors are of one standard deviation."""

    step: float
    """Change of the current when the trap takes an electron. It is always negative: an electron in
    a trap stops current. If the current is negative, change its sign before the search."""
    capture: float
    """Mean time in seconds that the trap waits empty."""
    emission: float
    """Mean time in seconds that the trap keeps the electron."""
    step_error: float
    capture_error: float
    emission_error: float

    @property
    def occupancy(self) -> float:
        """Part of the time that the trap is full."""
        return self.emission / (self.capture + self.emission)

    @property
    def lorentzian(self) -> Lorentzian:
        """The noise of this trap in a spectrum."""
        return Lorentzian.from_trap(self.step, self.capture, self.emission)

    def energy(self, temperature: float = 300.0) -> float:
        """Return how far the trap is above the energy of Fermi, in eV.

        A trap well below it is full most of the time. This is for a trap that has the same number
        of ways to be empty and to be full.
        """
        return BOLTZMANN * temperature * float(np.log(self.capture / self.emission))


@dataclass(frozen=True, eq=False)
class Jumps:
    """The traps in a signal, and the noise that remains without them."""

    traps: tuple[SingleTrap, ...]
    """From the one with the largest step."""
    full: NDArray[np.float32] = field(repr=False)
    """Probability that each trap is full at each time. The first index is the trap, and the others
    are the ones of the signal."""
    rest: Array = field(repr=False)
    """The signal without the jumps."""
    rate: float
    """Points in each second."""
    gains: tuple[float, ...]
    """How much each trap improves the logarithm of the likelihood, in the order of the search. The
    last one was not enough, if the search stopped before the largest number of traps."""
    needed: float
    """The improvement that a trap needs."""

    @property
    def jumps(self) -> Array:
        """The current of the traps alone: it is zero when they are empty."""
        steps = np.array([one.step for one in self.traps])
        return np.asarray(np.tensordot(steps, np.round(self.full), axes=1), float)

    def background(self, segment: float | None = None) -> Fit:
        """Fit the spectrum of what remains, such as the 1/f noise of the other traps.

        ``segment`` is the one of `Spectrum.from_signal`, in seconds.
        """
        rows = [Spectrum.from_signal(one, self.rate, segment) for one in np.atleast_2d(self.rest)]
        power = np.mean([one.power for one in rows], axis=0)
        averages = sum(float(one.averages or 1) for one in rows)
        return fit(Spectrum(rows[0].frequency, power, averages=averages))

    def __str__(self) -> str:
        """Say what was found."""
        if not self.traps:
            return "no single trap: the noise has no clear jumps"
        return "\n".join(
            f"trap {k + 1}: step {_with_error(one.step, one.step_error)}, "
            f"capture {_with_error(one.capture, one.capture_error)} s, "
            f"emission {_with_error(one.emission, one.emission_error)} s"
            for k, one in enumerate(self.traps)
        )


def _with_error(value: float, error: float) -> str:
    """Write a value with the digits that its error allows."""
    digits = 1 + int(np.floor(np.log10(abs(value))) - np.floor(np.log10(max(error, 1e-300))))
    text = f"{value:#.{min(max(digits, 1), 6)}g}".replace(".e", "e").removesuffix(".")
    return f"{text} ± {error:.1g}"


def _chain_of(traps: Iterable[Array]) -> tuple[Array, Array, Array]:
    """Return the probabilities of each change in one point, the levels and the first state.

    A trap is the logarithms of its step and its two times, in points. The states of several traps
    are all their combinations. The mean of the levels is zero, as the one of the signal.
    """
    move: Array = np.ones((1, 1))
    level: Array = np.zeros(1)
    start: Array = np.ones(1)
    for one in traps:
        step, capture, emission = (float(part) for part in np.exp(one))
        full = emission / (capture + emission)
        stay = float(np.exp(-1 / capture - 1 / emission))
        change = np.array([full, 1 - full]) * (1 - stay)
        both = np.array([[1 - change[0], change[0]], [change[1], 1 - change[1]]])
        move = np.kron(move, both)
        level = np.add.outer(level, [step * full, -step * (1 - full)]).ravel()
        start = np.asarray(np.kron(start, [1 - full, full]), float)
    return move, level, start


def _power_of(traps: Iterable[Array], frequency: Array) -> Array:
    """Return the power density of some traps. The frequency is in cycles per point."""
    total: Array = np.zeros(len(frequency))
    for one in traps:
        step, capture, emission = (float(part) for part in np.exp(one))
        stay = float(np.exp(-1 / capture - 1 / emission))
        size = step**2 * capture * emission / (capture + emission) ** 2
        wave = 2 * stay * np.cos(2 * np.pi * frequency)
        total += size * (1 - stay**2) / (1 - wave + stay**2)
    return total


def _depth(traps: int) -> int:
    """Return how many points the histories remember. More traps have many more histories."""
    return 3 if traps == 1 else 2


class _Search:
    """The likelihood of a signal with some traps and any other noise.

    The noise is a filter on white noise, with fixed poles and free gains. The poles go from slow to
    fast, so it can have any smooth spectrum.
    """

    def __init__(self, signals: Array) -> None:
        self.signals = signals
        points = signals.shape[1]
        low, high = 0.3 / points, 0.2
        count = int(np.ceil(1.5 * np.log10(high / low))) + 1
        slow = np.exp(-2 * np.pi * np.geomspace(low, high, count))
        # With a pole at 1 the mean value of the noise is free.
        self.poles = np.concatenate([[1.0], slow[1:], [0.0, -0.6]])
        self.frequency, self.power = self._spectrum(signals)
        rows = max(1, min(len(signals), SHORT // points))
        places = np.unique(np.linspace(0, len(signals) - 1, rows).astype(int))
        self.short = signals[places]
        self.pool = ThreadPoolExecutor(os.cpu_count())
        self.edge = 0.0

    @staticmethod
    def _spectrum(signals: Array) -> tuple[Array, Array]:
        """Return the power density with points that are even in the logarithm of the frequency."""
        length, last = signals.shape[1], 2.5 / signals.shape[1]
        places, powers = [], []
        while True:
            final = length < 2000
            end = 0.499 if final else 16 / (length // 8)
            frequency, power = welch(signals, nperseg=length, axis=1)
            power = power.mean(0) / 2
            edges = np.geomspace(last, end, max(2, round(12 * np.log10(end / last))) + 1)
            for low, high in pairwise(edges):
                inside = (frequency >= low) & (frequency < high)
                if inside.any():
                    places.append(frequency[inside].mean())
                    powers.append(power[inside].mean())
            if final:
                return np.array(places), np.array(powers)
            length, last = length // 8, end

    def noise(self, power: Array, gain: Array | None = None) -> Array:
        """Return the gains of the filter with this power density, and the logarithm of its size."""
        width = np.gradient(self.frequency)
        width = width / width.sum() + 0.02 / len(width)
        width = width / width.sum()
        turn = np.exp(2j * np.pi * self.frequency)
        parts = 1 / (turn - self.poles[:, None])
        logs = np.log(power)

        def far(values: Array) -> tuple[float, Array, Array]:
            shape = 1 + values[:-1] @ parts
            ratio = np.exp(logs - values[-1]) / np.abs(shape) ** 2
            return 0.5 * float(np.sum(width * (ratio - 1 - np.log(ratio)))), shape, ratio

        if gain is None:
            first = np.sqrt(-np.log(np.maximum(self.poles, 1e-9))) * 0.15
            first[0] = 10 / self.signals.shape[1]
            gain = np.append(np.where(self.poles > 0, np.minimum(first, 0.15), 0.15), 0.0)
            gain[-1] = np.sum(width * logs)
        values, damping = gain, 1e-3
        now, shape, ratio = far(values)
        for _ in range(60):
            slopes = np.vstack([2 * (parts / shape).real, np.ones(len(logs))]) * width
            push = slopes @ (ratio - 1)
            curve = (slopes * np.maximum(ratio, 0.3)) @ (slopes / width).T
            better = False
            while damping < 1e9:
                step = np.linalg.solve(curve + damping * np.diag(np.diag(curve)), push)
                trial = values + step
                if self._spare(trial[:-1]) >= 0:
                    after, next_shape, next_ratio = far(trial)
                    if after < now:
                        better = True
                        break
                damping *= 5
            if not better:
                break
            gained, values, now = now - after, trial, after
            shape, ratio, damping = next_shape, next_ratio, damping / 5
            if gained < 1e-7:
                break
        return values

    def _spare(self, gain: Array) -> float:
        """Say how well the filter forgets its first value. It has to be positive.

        The best mean value is often a constant, that is, a filter at the edge.
        """
        loop = np.diag(self.poles) - gain
        slow = 1 - float(np.abs(np.linalg.eigvals(loop)).max())
        return float(np.log(max(slow, 1e-12) * self.signals.shape[1]))

    @staticmethod
    def _with_lead(signals: Array) -> tuple[Array, int]:
        """Put the first points before the signal, in reverse, so that the filter knows where the
        noise starts. They do not count.
        """  # noqa: D205
        lead = signals.shape[1] // 5 // BLOCK * BLOCK
        return np.concatenate([signals[:, lead:0:-1], signals], axis=1), lead

    def likelihoods(
        self, values: Sequence[Array], traps: int, depth: int = 1, signals: Array | None = None
    ) -> list[Array]:
        """Return the logarithm of the likelihood of each block of the signal, for some values."""
        signals, lead = self._with_lead(self.signals if signals is None else signals)
        blocks = (signals.shape[1] - 1) // BLOCK + 1
        nothing = np.zeros((0, 1, 1), np.float32)
        out = np.zeros((len(values), len(signals), blocks))

        def one(job: tuple[int, int]) -> None:
            which, row = job
            chain = chains[which]
            gain, power = values[which][3 * traps : -1], float(np.exp(values[which][-1]))
            _chain.follow(
                signals[row],
                *chain,
                depth,
                self.edge,
                self.poles,
                gain,
                power,
                BLOCK,
                out[which, row],
                nothing,
            )

        chains = [_chain_of(one[: 3 * traps].reshape(-1, 3)) for one in values]
        list(self.pool.map(one, np.ndindex(len(values), len(signals))))
        return list(out[:, :, lead // BLOCK :].reshape(len(values), -1))

    def full(self, values: Array, traps: int, depth: int, signals: Array) -> NDArray[np.float32]:
        """Return the probability of each state at each time."""
        move, level, start = _chain_of(values[: 3 * traps].reshape(-1, 3))
        gain, power = values[3 * traps : -1], float(np.exp(values[-1]))
        signals, lead = self._with_lead(signals)
        states, points = len(level), signals.shape[1]
        out = np.zeros((len(signals), points, states), np.float32)
        for row, signal in enumerate(signals):
            shares = np.zeros((points + 1, states**depth, states), np.float32)
            one = np.zeros(1)
            _chain.follow(
                signal,
                move,
                level,
                start,
                depth,
                self.edge,
                self.poles,
                gain,
                power,
                points,
                one,
                shares,
            )
            _chain.back(shares, states, out[row])
        return out[:, lead:]

    def complete(self, traps: Array, guess: Array | None = None) -> Array:
        """Add to some traps the noise that they leave in the spectrum."""
        left = self.power - _power_of(list(traps.reshape(-1, 3)), self.frequency)
        return np.append(traps, self.noise(np.maximum(left, 0.03 * self.power), guess))

    def sharpen(self, values: Array, traps: int) -> float:
        """Find which part of the time between points each point takes. Return the likelihood."""
        best = -np.inf
        for edge in np.linspace(0, 1, 11):
            before, self.edge = self.edge, float(edge)
            now = float(self.likelihoods([values], traps)[0].sum())
            if now > best:
                best = now
            else:
                self.edge = before
        return best

    def clean(self, values: Array, traps: int) -> Array:
        """Return the signal without the jumps of these traps."""
        _, level, _ = _chain_of(values[: 3 * traps].reshape(-1, 3))
        jumps = self.full(values, traps, 1, self.signals) @ level
        rest = self.signals - jumps
        if self.edge and traps:
            # A point with a jump inside is between two levels. Take the mean of its neighbours.
            small = 0.3 * float(np.exp(values[: 3 * traps : 3]).min())
            row, at = np.nonzero(np.abs(np.diff(jumps, axis=1)) > small)
            row, at = row[at < rest.shape[1] - 2], at[at < rest.shape[1] - 2]
            rest[row, at + 1] = (rest[row, at] + rest[row, at + 2]) / 2
        return rest

    def separate(self, values: Array, traps: int) -> Array:
        """Find the noise again, from the signal without the jumps."""
        other = self.noise(self._spectrum(self.clean(values, traps))[1])
        both = [values, np.append(values[: 3 * traps], other)]
        return both[int(np.argmax([one.sum() for one in self.likelihoods(both, traps)]))]

    def climb(
        self,
        values: Array,
        traps: int,
        rounds: int = 60,
        depth: int = 1,
        all_free: bool = True,
        enough: float = 0.1,
    ) -> tuple[Array, float, Array]:
        """Improve some values. Return them with their likelihood and their covariance.

        If not all the values are free, the noise is always what the traps leave in the spectrum. It
        stops when two rounds in a row give less than ``enough``.
        """
        size = len(values) if all_free else 3 * traps
        small = np.full(size, 1e-3)
        small[3 * traps : -1] = 1e-5

        def whole(part: Array) -> Array:
            return part if all_free else self.complete(part, values[3 * traps :])

        gains = slice(3 * traps, size - 1)
        quiet = 0
        part, damping = values[:size].copy(), 1e-2
        (now,) = self.likelihoods([whole(part)], traps, depth)
        for _ in range(rounds):
            moved = [whole(part + one) for one in np.diag(small)]
            slopes = np.array(self.likelihoods(moved, traps, depth)) - now
            push = slopes.sum(1)
            curve = slopes @ slopes.T - np.outer(push, push) / len(now)
            unit = np.sqrt(np.diag(curve)) + 1e-12
            push, curve = push / unit, curve / np.outer(unit, unit)
            better = False
            while damping < 1e8:
                step = np.linalg.solve(curve + damping * np.eye(size), push) / unit * small
                step[: 3 * traps] = np.clip(step[: 3 * traps], -1, 1)
                trial = part + step
                if all_free and self._spare(trial[gains]) < 0:
                    # The best step along the edge.
                    here = self._spare(part[gains])
                    slope = np.zeros(size)
                    for k in range(3 * traps, size - 1):
                        other = part.copy()
                        other[k] += 1e-7
                        slope[k] = (self._spare(other[gains]) - here) * 1e7 * small[k] / unit[k]
                    side = np.linalg.solve(curve + damping * np.eye(size), slope)
                    lack = float(slope @ (step * unit / small)) + 0.9 * here
                    step -= side * lack / float(slope @ side) / unit * small
                    trial = part + step
                trial[: 3 * traps] = np.clip(trial[: 3 * traps], -6, 25)  # far from any real trap
                good = not all_free or self._spare(trial[gains]) >= 0
                if good:
                    (after,) = self.likelihoods([whole(trial)], traps, depth)
                if good and after.sum() > now.sum():
                    better = True
                    break
                damping *= 6
            if not better:
                break
            gained = after.sum() - now.sum()
            part, now, damping = trial, after, damping / 6
            quiet = quiet + 1 if gained < enough else 0
            if quiet == 2:
                break
        covariance = np.linalg.pinv(curve, hermitian=True) / np.outer(unit, unit)
        return whole(part), float(now.sum()), covariance * np.outer(small, small)

    def first(self, best: int = 3) -> Array | None:
        """Find the first values of one trap and its noise, from a grid of steps and times."""
        size = np.sqrt(2 * np.sum(self.power * np.gradient(self.frequency)))
        points = self.signals.shape[1]
        guesses: list[Array] = []
        for fast in np.geomspace(3, points / 30, 9):
            for ratio in (0.02, 0.06, 0.2, 0.6, 1.6, 5, 15, 50):
                times = (fast, fast * ratio) if ratio > 1 else (fast / ratio, fast)
                share = times[0] * times[1] / (times[0] + times[1]) ** 2
                if sum(times) > self.signals.size / VISITS:
                    continue
                for step in np.geomspace(0.3, 8, 8) * size:
                    new = np.log([step, *times])
                    if step**2 * share > 1.1 * size**2:
                        continue
                    if np.mean(_power_of([new], self.frequency) > 1.3 * self.power) > 0.25:
                        continue  # it makes more noise than there is
                    guesses.append(self.complete(new))
        if not guesses:
            return None
        for signals, keep in ((self.short, 12), (self.signals, best)):
            found = self.likelihoods(guesses, 1, signals=signals)
            order = np.argsort([-one.sum() for one in found], kind="stable")
            guesses = [guesses[k] for k in order[:keep]]
        looks = [self.climb(one, 1, rounds=8, all_free=False) for one in guesses]
        values = self.separate(max(looks, key=lambda one: one[1])[0], 1)
        return self.climb(values, 1, rounds=20)[0]

    def without(self, values: Array, traps: int) -> Array | None:
        """Look for a trap in the signal without the jumps of these ones."""
        if not traps:
            return self.first()
        rest = _Search(self.clean(values, traps))
        rest.edge = self.edge
        return rest.first()

    def again(self, values: Array, likelihood: float, traps: int) -> Array:
        """Look again for the old traps, that were found when the last one was still there."""
        for k in range(traps - 1):
            one = self.without(np.delete(values, slice(3 * k, 3 * k + 3)), traps - 1)
            if one is None:
                continue
            others = values[3 * k + 3 : 3 * traps]
            new = np.concatenate([values[: 3 * k], one[:3], others, one[3:]])
            new, now, _ = self.climb(new, traps)
            if now > likelihood:
                values, likelihood = new, now
        return values

    def sound(self, values: Array, traps: int) -> bool:
        """Say if each trap has enough jumps, and waits for enough points, to believe it.

        What is left of a jump that is not sharp looks like a trap that is faster than the points.
        """
        steps, *times = np.exp(values[: 3 * traps].reshape(-1, 3).T)
        long = times[0] + times[1]
        size = float(np.ptp(self.signals))
        seen = (long < self.signals.size / VISITS) & (np.min(times, axis=0) > FASTEST)
        return bool((seen & (steps < size)).all())


def find_jumps(signal: ArrayLike, rate: float, *, traps: int | None = None, most: int = 3) -> Jumps:
    """Find the single traps in the current of a small device.

    Each trap makes the current jump between two values. The signal is the sum of all of them and of
    another noise, with any spectrum: the traps that are too weak to see one by one, the amplifier,
    a slow drift. A method that takes this noise for white finds traps where there are none.

    Parameters
    ----------
    signal
        Current at times that are evenly spaced. Several signals of the same device are the rows of
        a table.
    rate
        Points in each second. A trap needs to wait some 3 points or more in each state.
    traps
        Number of traps. By default, the data decide.
    most
        Largest number of traps that it looks for.

    Examples
    --------
    >>> from flickernoise import find_jumps, noise_signal, telegraph_signal
    >>> noise = noise_signal(lambda f: 1e-20 / f, duration=4, rate=5000, seed=1)
    >>> trap = telegraph_signal(-1e-9, capture=0.01, emission=0.002, duration=4, rate=5000, seed=2)
    >>> found = find_jumps(noise + trap, rate=5000)
    >>> print(found)
    trap 1: step -9.95e-10 ± 6e-12, capture 0.0089 ± 0.0006 s, emission 0.0018 ± 0.0001 s
    """
    data = np.array(signal, float)
    if data.ndim not in (1, 2) or data.shape[-1] < 2000:
        raise ValueError(
            "the signal needs 2000 points or more, in a list or in the rows of a table"
        )
    if not np.isfinite(data).all():
        raise ValueError("the signal has values that are not numbers")
    if not rate > 0:
        raise ValueError("the rate has to be positive")
    if (most if traps is None else traps) < 0:
        raise ValueError("the number of traps cannot be negative")
    rows = np.atleast_2d(data)
    rows = rows - rows.mean(1)[:, None]
    unit = float(rows.std())
    if not unit > 0:
        raise ValueError("the signal is constant")
    rows = rows / unit
    pieces = -(-rows.shape[1] // PIECE)
    length = rows.shape[1] // pieces
    search = _Search(rows[:, : pieces * length].reshape(-1, length).copy())

    values, now, covariance = search.climb(search.complete(np.zeros(0)), 0)
    short = now  # the same with the shortest histories, to compare with the first results
    needed = 1.5 * float(np.log(search.signals.size)) + SEARCH
    gains: list[float] = []
    count = 0
    while count < (most if traps is None else traps):
        one = search.without(values, count)
        if one is None:
            break
        new = np.concatenate([values[: 3 * count], one])
        if count == 0:
            search.sharpen(new, 1)
        new, after, wide = search.climb(new, count + 1)
        gain = after - short
        if traps is not None or gain > needed / 4:
            new = search.again(new, after, count + 1)
            new, after, wide = search.climb(new, count + 1)
            gain = after - short
            if traps is not None or gain > needed / 2:
                # Longer histories are slow with many traps, and change little.
                rounds = 60 if count < 2 else 3
                new, after, wide = search.climb(new, count + 1, rounds, _depth(count + 1))
                gain = after - now
        gains.append(gain)
        if traps is None and not (gain > needed and search.sound(new, count + 1)):
            break
        values, now, covariance, count = new, after, wide, count + 1
        short = float(search.likelihoods([values], count)[0].sum())

    spare = rows.shape[1] - pieces * length
    depth = _depth(count) if count < 3 else 1  # more needs too much memory
    chances = search.full(values, count, depth, search.signals)
    chances = chances.reshape(len(rows), pieces * length, -1)
    if spare:  # the last points, that do not fill a piece
        last = search.full(values, count, depth, rows[:, -length:].copy())
        chances = np.concatenate([chances, last[:, -spare:]], axis=1)
    errors = np.sqrt(np.diag(covariance))
    found = []
    for k in range(count):
        step, capture, emission = (float(one) for one in np.exp(values[3 * k : 3 * k + 3]))
        far = errors[3 * k : 3 * k + 3]
        found.append(
            SingleTrap(
                step=-step * unit,
                capture=capture / rate,
                emission=emission / rate,
                step_error=step * unit * float(far[0]),
                capture_error=capture / rate * float(far[1]),
                emission_error=emission / rate * float(far[2]),
            )
        )
        if min(capture, emission) < 3:
            warnings.warn(
                "a trap jumps faster than 3 points of the signal: its step and its times are not "
                "right. Measure with a higher rate.",
                stacklevel=2,
            )
    order = sorted(range(count), key=lambda k: found[k].step)
    bits = np.arange(2**count)
    full = np.array([chances[..., (bits >> (count - 1 - k)) & 1 == 1].sum(-1) for k in order])
    full = full.reshape(count, *data.shape).astype(np.float32)
    steps = np.array([found[k].step for k in order])
    return Jumps(
        traps=tuple(found[k] for k in order),
        full=full,
        rest=np.asarray(data - np.tensordot(steps, full.astype(float), axes=1)),
        rate=float(rate),
        gains=tuple(gains),
        needed=needed,
    )
