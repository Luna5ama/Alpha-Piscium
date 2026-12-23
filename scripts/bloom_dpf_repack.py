"""Reduce exact D1 texture reads by packing proportional RGB coefficients."""

import math
import warnings
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from bloom_dpf_model import stage_arrays


@dataclass(frozen=True)
class Move:
    covered: tuple
    tile: tuple = ()
    fractions: tuple = ()


def expand(stage, *, decimals=None):
    offsets, gains = stage_arrays(stage)
    if decimals is not None:
        offsets = np.round(offsets, decimals)
        gains = np.round(gains, decimals)

    grid = defaultdict(lambda: np.zeros(3, np.float64))
    for (x, y), rgb in zip(offsets, gains, strict=True):
        if not np.any(rgb):
            continue
        ix, iy = math.floor(x), math.floor(y)
        for u, wx in ((ix, 1.0 - x + ix), (ix + 1, x - ix)):
            for v, wy in ((iy, 1.0 - y + iy), (iy + 1, y - iy)):
                contribution = rgb * (wx * wy)
                if np.any(contribution):
                    grid[u, v] += contribution
    return dict(grid)


def candidates(grid):
    chroma = {p: tuple(np.round(v / v.max(), 12)) for p, v in grid.items()}
    moves = []
    for p in sorted(grid):
        x, y = p
        moves.append(Move((p,)))
        for q in ((x + 1, y), (x, y + 1)):
            if chroma.get(q) == chroma[p]:
                moves.append(Move((p, q)))
        tile = (p, (x + 1, y), (x, y + 1), (x + 1, y + 1))
        if any(chroma.get(q) != chroma[p] for q in tile[1:]):
            continue

        weight = np.array([grid[q].max() for q in tile])
        determinant = weight[0] * weight[3] - weight[1] * weight[2]
        if determinant == 0.0:
            moves.append(Move(tile, tile, (1.0,) * 4))
            continue
        for i in (0, 3) if determinant > 0 else (1, 2):
            rank_one = weight.copy()
            rank_one[i] = weight[i ^ 1] * weight[i ^ 2] / weight[i ^ 3]
            fractions = np.minimum(1.0, rank_one / weight)
            moves.append(Move(tuple(q for j, q in enumerate(tile) if j != i), tile, tuple(fractions)))
    return moves


def choose(grid, moves):
    sites = {p: i for i, p in enumerate(sorted(grid))}
    n = len(sites)
    row, col = [], []
    for i, move in enumerate(moves):
        row.extend(sites[p] for p in move.covered)
        row.extend(n + sites[p] for p in move.tile)
        col.extend([i] * (len(move.covered) + len(move.tile)))
    count = len(moves)
    matrix = coo_matrix((np.ones(len(row)), (row, col)), shape=(2 * n, count)).tocsc()
    # Each site is covered once. The four corners of a square exclude other
    # squares, but its single remaining corner can still join a pair.
    coverage = LinearConstraint(matrix, np.r_[np.ones(n), np.zeros(n)], np.ones(2 * n))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options.*")
        result = milp(
            np.ones(count),
            integrality=np.ones(count),
            bounds=Bounds(0, 1),
            constraints=coverage,
            options={"mip_rel_gap": 0.002, "time_limit": 25, "threads": 1},
        )
    if result.x is None or np.any(abs(result.x - np.round(result.x)) > 1e-5):
        return None
    return [move for move, selected in zip(moves, result.x, strict=True) if selected > 0.5]


def emit(grid, moves):
    remaining = {point: value.copy() for point, value in grid.items()}
    offsets, weights = [], []

    def append(points, values):
        scalar = values.max(axis=1)
        total = scalar.sum()
        if not total:
            return
        positions = np.array(points)
        center = positions[0] + np.sum((positions - positions[0]) * scalar[:, None], axis=0) / total
        offsets.append(center.tolist())
        weights.append(values.sum(axis=0).tolist())

    for move in moves:
        if not move.tile:
            continue
        part = np.array([grid[p] for p in move.tile]) * np.asarray(move.fractions)[:, None]
        append(move.tile, part)
        for p, value in zip(move.tile, part, strict=True):
            remaining[p] -= value
    for move in moves:
        if not move.tile:
            append(move.covered, np.array([remaining[p] for p in move.covered]))
    return {"offsets": offsets, "rgb_weights": weights}


def relative_difference(reference, candidate):
    keys = sorted(reference.keys() | candidate.keys())
    empty = np.zeros(3)
    expected = np.array([reference.get(k, empty) for k in keys])
    actual = np.array([candidate.get(k, empty) for k in keys])
    error = np.linalg.norm(actual - expected)
    mass = np.linalg.norm(expected)
    return float(error / mass) if mass else (math.inf if error else 0.0)


def pack_stage(stage):
    """Return an exact smaller stage, or retain the input if no such stage was found."""
    if len(stage["offsets"]) < 2:
        return None
    try:
        grid = expand(stage)
    except ValueError:
        return None
    if not grid:
        return None
    moves = candidates(grid)
    largest = dict.fromkeys(grid, 1)
    for move in moves:
        for point in move.covered:
            largest[point] = max(largest[point], len(move.covered))
    if math.ceil(math.fsum(1 / count for count in largest.values()) - 1e-10) >= len(stage["offsets"]):
        return None

    selected = choose(grid, moves)
    if selected is None:
        return None
    packed = emit(grid, selected)
    if len(packed["offsets"]) >= len(stage["offsets"]):
        return None
    try:
        error = relative_difference(grid, expand(packed))
        decimal_error = relative_difference(expand(stage, decimals=9), expand(packed, decimals=9))
    except ValueError:
        return None
    if not (error <= 2e-11 and decimal_error <= 8e-7):
        return None
    return packed, {
        "before": len(stage["offsets"]),
        "after": len(packed["offsets"]),
        "coefficient_relative_l2": error,
        "export_relative_l2": decimal_error,
    }
