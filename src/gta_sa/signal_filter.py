"""Where a traffic light is in its cycle, from camera colour readings + known signal timing (2026-12-22).

The camera loses a light when the car stands under it (within 6 m it reads green as green 13% of
the time). The timing is fixed, though: 6.67 s green, 1.33 s amber, 13.85 s red. This filter keeps a
probability for every moment of the cycle, moves it on with time and weighs it with each reading,
using how often the detector says what at which distance (measured on recordings). It starts from
"unknown" once per drive and never gets the game's own light state.

All lights of the city run on ONE clock (recordings: the same signal group drifts <= 0.13 s over 239
repeats, group 2 turns green 8.0 s after group 1 in 64 of 64), so what was seen at the last light still
counts at the next one (``set_group``) and in the next drive (``new_drive``: 30 drives over 17 minutes,
teleports in between, every green within 0.4 s of one 21.85 s clock). On 110 recorded drives that cut the log loss from 0.36 to 0.29.
"""
from __future__ import annotations

import numpy as np

GREEN_S, AMBER_S, RED_S = 6.67, 1.33, 13.85
STEP_S = 0.05
N = round((GREEN_S + AMBER_S + RED_S) / STEP_S)
_T = (np.arange(N) + 0.5) * STEP_S
PHASE = np.where(_T < GREEN_S, 0, np.where(_T < GREEN_S + AMBER_S, 1, 2))
DIST_EDGES = (6.0, 12.0, 20.0, 35.0)          # beyond the last edge + 20 m: reading not used
MAX_M = 55.0
# P(detector class none/red/amber/green | phase green/amber/red), per distance bin (data/v16 recordings)
LIKELIHOOD = np.array([
    [[0.166, 0.157, 0.113, 0.565], [0.259, 0.235, 0.342, 0.164], [0.225, 0.524, 0.172, 0.079]],
    [[0.163, 0.123, 0.114, 0.599], [0.265, 0.317, 0.268, 0.150], [0.093, 0.751, 0.095, 0.061]],
    [[0.130, 0.080, 0.059, 0.731], [0.233, 0.303, 0.254, 0.210], [0.058, 0.849, 0.049, 0.044]],
    [[0.134, 0.053, 0.059, 0.754], [0.302, 0.196, 0.342, 0.160], [0.066, 0.835, 0.061, 0.038]],
    [[0.220, 0.046, 0.148, 0.586], [0.281, 0.197, 0.405, 0.117], [0.136, 0.680, 0.130, 0.053]]])
TEMPER = 0.10                                  # neighbouring frames repeat each other's errors


# A standing car sees the same picture again and again: a repeated reading adds less and less.
REPEAT_STEPS = 10.0
GROUP_OFFSET_S = GREEN_S + AMBER_S             # group 2 turns green this long after group 1
# No colour lasts longer than the 13.85 s red. A standing camera that reads the same colour for longer
# is not looking at our light (show drive 2026-12-22: "red" for 44 s through two greens): go back to
# what was known before the car stood there, and ignore that reading until it changes.
STUCK_READING_S = 16.0
RECENT_S, RECENT_MIN, AGAINST_SHARE = 1.2, 6, 0.8      # ``against_green``


# The light seen CHANGING from red to green while the car stands: green for CHANGE_GREEN_S after CHANGE_RED_S of
# red / amber was a true green in 182 of 184 recorded cases, 0.1 s older than the first green picture (5-95 %:
# 0.4-0.74 s after 5 pictures). Taken frame by frame that needed 2 s and more, a third of the green (2026-12-22).
CHANGE_RED_S, CHANGE_RED_MIN, CHANGE_RED_SHARE = 1.0, 6, 0.9
CHANGE_GREEN_S, CHANGE_GREEN_MIN = 0.3, 4
CHANGE_LAG_S, CHANGE_SD_S, CHANGE_SURE = 0.1, 0.15, 0.98
CHANGE_RANGE_M = (4.0, 25.0)
# Carrying the clock into the next drive: blur, chance that it is plain wrong, longest break.
CARRY_SD_S, CARRY_SD_PER_S, CARRY_DOUBT, CARRY_MAX_S = 0.15, 0.002, 0.03, 300.0


class SignalFilter:
    def __init__(self, table: np.ndarray | None = None, temper: float = TEMPER):
        self.table, self.temper = LIKELIHOOD if table is None else table, temper
        self.reset()

    def reset(self) -> None:
        self.p, self._carry = np.full(N, 1.0 / N), 0.0
        self._before = self.p                                        # the same clock without the repeated readings
        self.group: int | None = None
        self.new_light()

    def new_light(self) -> None:
        """Another light comes up: forget which colour the camera kept repeating, keep the clock."""
        self._last, self._repeat, self._same_s, self.distrust = -1, 0, 0.0, False
        self._recent: list[tuple[float, bool]] = []                  # (age s, reads red / amber)
        self._stood: list[tuple[float, int]] = []                    # (age s, colour) while standing
        self._change_used = False
        self._before = self.p

    def new_drive(self, elapsed_s: float) -> None:
        """Another drive starts this long after the last reading. Only the camera and the car's own clock are
        used: the first light of a drive no longer hangs on the camera alone (game, 2026-12-22: it read red
        through a whole green and the car stood there)."""
        if not 0.0 <= elapsed_s <= CARRY_MAX_S:
            self.reset()
            return
        self.p = np.roll(self.p, int(round((self._carry * STEP_S + elapsed_s) / STEP_S)))
        self._carry = 0.0
        spread = CARRY_SD_S + CARRY_SD_PER_S * elapsed_s
        w = np.exp(-0.5 * ((np.arange(N) - N // 2) * STEP_S / spread) ** 2)
        w = np.roll(w / w.sum(), -(N // 2))
        self.p = np.real(np.fft.ifft(np.fft.fft(self.p) * np.fft.fft(w))).clip(0.0)
        self.p = (1.0 - CARRY_DOUBT) * self.p / self.p.sum() + CARRY_DOUBT / N
        self.new_light()

    def set_group(self, group: int) -> None:
        """The light ahead belongs to this signal group: shift the clock if it was the other one."""
        if self.group in (1, 2) and group in (1, 2) and group != self.group:
            k = round(GROUP_OFFSET_S / STEP_S) * (-1 if group == 2 else 1)
            self.p, self._before = np.roll(self.p, k), np.roll(self._before, k)
        self.group = group

    @staticmethod
    def _advance(p: np.ndarray, k: int) -> np.ndarray:
        p = np.roll(p, k)
        return 0.98 * p + 0.01 * (np.roll(p, 1) + np.roll(p, -1))     # timing is not exact

    def update(self, probs, light_m: float, dt: float, speed_mps: float = 5.0) -> np.ndarray:
        """-> P(green), P(amber), P(red) now."""
        steps = self._carry + max(0.0, dt) / STEP_S
        k = int(steps)
        self._carry = steps - k
        p, before = self._advance(self.p, k), self._advance(self._before, k)
        if probs is not None and np.all(np.isfinite(probs)) and 0.0 < light_m <= MAX_M:
            q = np.asarray(probs, float)
            top = int(q.argmax())
            same = speed_mps < 1.0 and top == self._last
            self._repeat = self._repeat + 1 if same else 0
            self._same_s = self._same_s + max(0.0, dt) if same else 0.0
            changed, self._last = top != self._last, top
            if not same and not (self.distrust and not changed):
                before = None                                         # fresh evidence: counts for both
            if top != 0 and self._same_s > STUCK_READING_S:
                self.distrust, p = True, before if before is not None else p
            elif self.distrust and changed:
                self.distrust = False
            stuck = self.distrust
            self._recent = [(a + dt, r) for a, r in self._recent if a + dt <= RECENT_S]
            if top != 0:
                self._recent.append((0.0, top != 3))
            # "none" = the camera does not see the light: no evidence either way. (Read through the
            # table it counted as weak evidence for green, and ten times a second that talked waiting
            # cars into leaving at red: game drives, 2026-12-22.)
            seen = self.table[int(np.searchsorted(DIST_EDGES, light_m))][:, 1:]
            like = q[0] / 3.0 + (seen / seen.sum(1, keepdims=True)) @ q[1:]
            if not stuck:
                p = p * like[PHASE] ** (self.temper / (1.0 + self._repeat / REPEAT_STEPS))
            green_s = self._change(top, light_m, dt, speed_mps)
            if green_s is not None:
                fresh = np.exp(-0.5 * ((_T - green_s) / CHANGE_SD_S) ** 2)
                p = CHANGE_SURE * fresh / fresh.sum() + (1.0 - CHANGE_SURE) * p / p.sum()
                before, self.distrust = None, False
        p = p + 1e-6 / N
        self.p = p / p.sum()
        self._before = self.p if before is None else before / before.sum()
        return np.bincount(PHASE, self.p, minlength=3)

    def _change(self, top: int, light_m: float, dt: float, speed_mps: float) -> float | None:
        """Seconds since the light turned green, once, when the standing car has just watched it change."""
        if speed_mps >= 1.0 or not CHANGE_RANGE_M[0] < light_m < CHANGE_RANGE_M[1]:
            self._stood, self._change_used = [], False
            return None
        self._stood = [(a + dt, c) for a, c in self._stood if a + dt < 4.0] + [(0.0, top)]
        n = 0
        while n < len(self._stood) and self._stood[-1 - n][1] == 3:
            n += 1
        if n == 0:
            self._change_used = False
        if self._change_used or n < CHANGE_GREEN_MIN or n == len(self._stood):
            return None
        first = self._stood[-n][0]
        red = [c in (1, 2) for a, c in self._stood[:-n] if a - first <= CHANGE_RED_S]
        if first < CHANGE_GREEN_S or self._stood[0][0] - first < CHANGE_RED_S or len(red) < CHANGE_RED_MIN \
                or sum(red) < CHANGE_RED_SHARE * len(red):
            return None
        self._change_used = True
        return first + CHANGE_LAG_S

    @property
    def against_green(self) -> bool:
        """The camera has just been reading red / amber for a second. The clock can be wrong about WHEN the
        green began (three of four red runs in 120 simulated drives, 2026-12-22): do not go then."""
        n = len(self._recent)
        return not self.distrust and n >= RECENT_MIN and sum(r for _, r in self._recent) >= AGAINST_SHARE * n

    def ahead(self, seconds: float) -> np.ndarray:
        """P(green), P(amber), P(red) this many seconds from now."""
        return np.bincount(PHASE, np.roll(self.p, int(seconds / STEP_S)), minlength=3)
