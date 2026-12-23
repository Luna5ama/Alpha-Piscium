"""Spatial impulse simulation and unit injection responses for the DPF solver."""

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

import bloom_dpf_model as model
from bloom_dpf_fit import coarse_target, measure, readout_geometry
from bloom_dpf_target import target_kernel


def axis_terms(position):
    nearest = round(position)
    if abs(position - nearest) <= 16 * math.ulp(max(1.0, abs(position))):
        position = nearest
    low = math.floor(position)
    fraction = position - low
    if fraction == 0:
        return ((low, 1.0),)
    return ((low, 1 - fraction), (low + 1, fraction))


class Stencil:
    def __init__(self, source, destination, offsets):
        self.source = source
        self.destination = destination
        self.taps = []
        for ox, oy in offsets:
            terms = []
            for y, wy in axis_terms(oy):
                for x, wx in axis_terms(ox):
                    coefficient = wx * wy
                    shift = (y, x)
                    start = tuple(
                        max(a, b - k) for a, b, k in zip(destination.start, source.start, shift, strict=True)
                    )
                    end = tuple(
                        min(a, b - k) for a, b, k in zip(destination.end, source.end, shift, strict=True)
                    )
                    if any(a > b for a, b in zip(start, end, strict=True)):
                        continue
                    out = (
                        ...,
                        *(
                            slice(a - o, b - o + 1)
                            for a, b, o in zip(start, end, destination.start, strict=True)
                        ),
                    )
                    inp = (
                        ...,
                        *(
                            slice(a + k - o, b + k - o + 1)
                            for a, b, k, o in zip(start, end, shift, source.start, strict=True)
                        ),
                    )
                    terms.append((inp, out, coefficient))
            self.taps.append(terms)

    def apply(self, source, weights, dest=None):
        if dest is None:
            dest = np.zeros((len(source), weights.shape[1], *self.destination.shape), np.float32)
        for w, terms in zip(weights, self.taps, strict=True):
            for inp, out, value in terms:
                if value:
                    dest[out] += source[inp] * (w * value)[:, None, None]
        return dest


@dataclass(frozen=True)
class Window:
    start: tuple
    shape: tuple

    @property
    def end(self):
        return tuple(a + n - 1 for a, n in zip(self.start, self.shape, strict=True))

    def union(self, other):
        start = tuple(min(a, b) for a, b in zip(self.start, other.start, strict=True))
        end = tuple(max(a, b) for a, b in zip(self.end, other.end, strict=True))
        return Window(start, tuple(b - a + 1 for a, b in zip(start, end, strict=True)))


def support(source, positions, src_side, dst_side, down):
    scale, bias = (1.0, 0.0) if down is None else ((2.0, 0.5) if down else (0.5, -0.25))
    start, end = [], []
    for axis, (lo, hi) in enumerate(zip(source.start, source.end, strict=True)):
        shift = positions[:, 1 - axis]
        left = max(0, math.ceil((lo - 1 - bias - float(shift.max())) / scale))
        right = min(dst_side - 1, math.floor((hi + 1 - bias - float(shift.min())) / scale))
        if down is False:
            if lo == 0:
                left = 0
            if hi == src_side - 1:
                right = dst_side - 1
        start.append(min(left, dst_side - 1))
        end.append(max(right, start[-1]))
    return Window(tuple(start), tuple(b - a + 1 for a, b in zip(start, end, strict=True)))


class Carrier(NamedTuple):
    angle: float
    level: int
    short: np.ndarray
    short_weights: np.ndarray
    long: np.ndarray
    long_weights: np.ndarray


class Pyramid:
    """Evaluate each level in the smallest window containing its nonzero support."""

    def __init__(self, depth, radius, outer, phases):
        self.depth = depth
        self.radius = radius
        self.outer = outer
        self.period = 2**depth
        self.side = 2 * self.period * math.ceil((outer + self.period + 8) / self.period)
        self.pool = 8
        self.phases = tuple((x % self.period, y % self.period) for x, y in phases)
        self.roi, self.regions = readout_geometry(self.side, self.phases, radius)
        coords = np.asarray([(self.side // 2 + y, self.side // 2 + x) for x, y in self.phases])
        lo, hi = coords.min(axis=0), coords.max(axis=0)
        self.input_window = Window(tuple(lo), tuple(hi - lo + 1))
        self.impulse = np.zeros((len(coords), 1, *self.input_window.shape), np.float32)
        self.impulse[np.arange(len(coords)), 0, coords[:, 0] - lo[0], coords[:, 1] - lo[1]] = 1.0

    def predict(self, positions, weights, injection, *, features=()):
        raw = [self.impulse]
        raw_windows = [self.input_window]
        for i, (p, w) in enumerate(zip(positions[: self.depth], weights[: self.depth], strict=True)):
            source = raw[-1]
            window = raw_windows[-1]
            src_side, dst_side = self.side >> i, self.side >> (i + 1)
            dst = support(window, p, src_side, dst_side, True)
            op = model.Filter(
                window.shape,
                dst.shape,
                p,
                down=True,
                start=dst.start,
                source_start=window.start,
                full_source=(src_side,) * 2,
            )
            raw.append(op.apply(source, w))
            raw_windows.append(dst)

        feature_windows = [[] for _ in range(self.depth)]
        offsets, probabilities = injection
        injection_weights = [p * self.mass for p in probabilities]
        windows = [
            support(r, p, self.side >> i, self.side >> i, None)
            for i, (r, p) in enumerate(zip(raw_windows[1:], offsets, strict=True), 1)
        ]
        for branch in features:
            level = branch.level
            size = self.side >> level
            carrier_window = support(raw_windows[level], branch.short, size, size, None)
            feature_windows[level].append((branch, carrier_window))
            windows[level - 1] = windows[level - 1].union(
                support(carrier_window, branch.long, size, size, None)
            )
        window = windows[-1]
        image = Stencil(raw_windows[-1], window, offsets[-1]).apply(raw[-1], injection_weights[-1])
        for level in range(self.depth - 1, -1, -1):
            p, w = positions[self.depth + level], weights[self.depth + level]
            src_side, dst_side = self.side >> (level + 1), self.side >> level
            if level == 0:
                start, shape = self.roi
                dst = Window(start, shape)
                pooled = model.Filter(
                    window.shape,
                    (self.side // self.pool,) * 2,
                    p,
                    pool=self.pool,
                    source_start=window.start,
                    full_source=(src_side,) * 2,
                )
                outer = pooled.apply(image, w)
            else:
                dst = support(window, p, src_side, dst_side, False).union(windows[level - 1])
            op = model.Filter(
                window.shape,
                dst.shape,
                p,
                start=dst.start,
                source_start=window.start,
                full_source=(src_side,) * 2,
            )
            image = op.apply(image, w)
            if level:
                Stencil(raw_windows[level], dst, offsets[level - 1]).apply(
                    raw[level], injection_weights[level - 1], image
                )
                for branch, carrier_window in feature_windows[level]:
                    first = Stencil(raw_windows[level], carrier_window, branch.short)
                    carrier = first.apply(raw[level], branch.short_weights)
                    second = Stencil(carrier_window, dst, branch.long)
                    long_weights = branch.long_weights * self.mass
                    second.apply(carrier, long_weights, image)
            window = dst
        return image, outer


class JointDPF(Pyramid):
    def __init__(self, recipe, depth, radius, outer, phases):
        super().__init__(depth, radius, outer, phases)
        self.size = recipe.size
        self.shape_limit = radius - 16
        complete = target_kernel(recipe, outer)
        self.mass = complete.sum(axis=(1, 2), dtype=np.float64)
        if not self.mass.any():
            raise ValueError("The DPF target has zero total mass")
        section = slice(outer - radius, outer + radius + 1)
        self.target = complete[:, section, section].copy()
        self.coarse, self.outer_mask = coarse_target(
            complete, self.side, self.phases, self.pool, self.shape_limit
        )

    def metrics(self, image, outer):
        return measure(
            image,
            self.target,
            outer,
            self.coarse,
            self.outer_mask,
            self.regions,
            self.phases,
            self.radius,
            self.pool,
            self.size,
            self.shape_limit,
        )


def arrays(stages):
    positions, gains = zip(*(model.stage_arrays(stage) for stage in stages), strict=True)
    return list(positions), list(gains)


def injection_responses(down, up, radius, outer, phases, cancelled=None):
    """One independent channel per unit injection, with the same windows as RGB evaluation."""
    levels = len(down)
    positions = [row[:, :2] for row in (*down, *up)]
    gains = [row[:, 2:3].astype(np.float32) for row in (*down, *up)]
    centers = [np.zeros((1, 2))] * levels
    units = [v[None, :] for v in np.eye(levels, dtype=np.float32)]
    near, far = [], []
    for phase in phases:
        if cancelled and cancelled():
            raise InterruptedError("Fit cancelled")
        m = Pyramid(levels, radius, outer, [phase])
        m.mass = np.ones(levels, dtype=np.float32)
        fine, pooled = m.predict(positions, gains, (centers, units))
        near.append(fine[0])
        far.append(pooled[0, 1:].copy())
    return np.stack(near), np.stack(far), m.side
