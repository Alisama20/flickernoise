"""Compiled loops of `find_jumps`: a hidden Markov chain on a noise that remembers its past."""

from __future__ import annotations

import numpy as np
from numba import njit
from numpy.typing import NDArray

Array = NDArray[np.float64]
TINY = 1e-10  # a state with this probability is not followed
FAR = 40.0  # nor a change that is so many times less probable, in logarithm


@njit(cache=True, nogil=True, fastmath={"contract", "reassoc", "nsz"}, error_model="numpy")
def follow(
    signal: Array,
    move: Array,
    level: Array,
    start: Array,
    depth: int,
    edge: float,
    poles: Array,
    gain: Array,
    power: float,
    block: int,
    out: Array,
    shares: NDArray[np.float32],
) -> None:
    """Find the logarithm of the likelihood of each block of a signal.

    The noise depends on where the jumps were, so there is one prediction of the noise for each
    history of the traps. A history is the state in the last ``depth`` points: two of them that only
    differ before are joined, with their probabilities.

    Each point is the mean of the signal in a part ``edge`` of the time between points. If a jump is
    inside this part, the point has a value between both levels.

    ``shares`` gets, for each time and history, the probability of each state ``depth`` points
    before. Give it empty to skip this.
    """
    states, size = len(level), len(poles)
    many = states**depth
    oldest = many // states
    chance, chances = np.zeros(many), np.zeros(many)
    memory, after = np.zeros((many, size)), np.zeros((many, size))
    ahead, weight = np.zeros(many), np.zeros(states)
    for s in range(states):
        chance[s] = start[s]  # all the histories begin in the state 0, without any effect
    half, front = 0.5 / power, -0.5 * np.log(2 * np.pi * power)
    # Mean level of a point after a change, and how much of its error comes from the noise.
    middle, noise, factor = (
        np.zeros((states, states)),
        np.zeros((states, states)),
        np.zeros((states, states)),
    )
    for i in range(states):
        for j in range(states):
            jump = level[i] - level[j]
            middle[i, j] = level[j] + 0.5 * edge * jump
            noise[i, j] = power / (power + edge * (1 / 3 - edge / 4) * jump**2)
            factor[i, j] = move[i, j] * np.sqrt(noise[i, j])
    keep = shares.shape[0] > 0
    out[:] = 0.0
    for k in range(len(signal)):
        low = np.inf
        for s in range(many):
            if chance[s] > TINY:
                total = 0.0
                for c in range(size):
                    total += memory[s, c]
                ahead[s] = signal[k] - total
                i = s % states
                for j in range(states):
                    low = min(low, noise[i, j] * (ahead[s] - middle[i, j]) ** 2)
        norm = 0.0
        for new in range(many):
            j = new % states
            total = push = 0.0
            for c in range(size):
                after[new, c] = 0.0
            for old in range(states):
                s = old * oldest + new // states
                weight[old] = 0.0
                if chance[s] > TINY:
                    i = s % states
                    far = ahead[s] - middle[i, j]
                    cost = half * (noise[i, j] * far * far - low)
                    far *= noise[i, j]
                    if cost < FAR:
                        one = chance[s] * factor[i, j] * np.exp(-cost)
                        weight[old] = one
                        total += one
                        push += one * far
                        for c in range(size):
                            after[new, c] += one * memory[s, c]
            chances[new] = total
            norm += total
            if total > 0:
                push /= total
                for c in range(size):
                    after[new, c] = poles[c] * after[new, c] / total + gain[c] * push
                if keep:
                    for old in range(states):
                        shares[k, new, old] = weight[old] / total
        if not norm > 0:
            out[:] = -np.inf
            return
        out[k // block] += np.log(norm) - half * low + front
        for s in range(many):
            chances[s] /= norm
        chance, chances = chances, chance
        memory, after = after, memory
    if keep:
        for s in range(many):
            shares[len(signal), s, 0] = chance[s]


@njit(cache=True, nogil=True)
def back(shares: NDArray[np.float32], states: int, out: NDArray[np.float32]) -> None:
    """Find the probability of each state at each time, from what `follow` left in ``shares``."""
    size, many = shares.shape[0] - 1, shares.shape[1]
    oldest = many // states
    later, now = np.zeros(many), np.zeros(many)
    for s in range(many):
        later[s] = shares[size, s, 0]
    out[:] = 0.0
    for k in range(size - 1, -1, -1):
        now[:] = 0.0
        for new in range(many):
            out[k, new % states] += later[new]
            if later[new] > 0:
                for old in range(states):
                    now[old * oldest + new // states] += later[new] * shares[k, new, old]
        later, now = now, later
