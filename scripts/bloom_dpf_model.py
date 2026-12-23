"""CPU model of a dyadic Bloom cascade, with the GLSL bilinear footprints."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

REFERENCE = Path(__file__).with_name("assets") / "bloom-dpf-reference.npz"
LEVELS = 8


def stage_arrays(stage):
    """Check a serialized stencil before simulation, repacking or GLSL generation."""
    offsets = np.asarray(stage["offsets"])
    gains = np.asarray(stage["rgb_weights"])
    if offsets.ndim != 2 or offsets.shape[1] != 2 or gains.shape != (len(offsets), 3) or not len(offsets):
        raise ValueError("A coefficient stage requires an XY offset and RGB gain per tap")
    if offsets.dtype.kind not in "iuf" or gains.dtype.kind not in "iuf":
        raise ValueError("Bloom offsets and coefficients must be numbers")
    if not np.isfinite(offsets).all() or not np.isfinite(gains).all() or np.any(gains < 0):
        raise ValueError("Bloom needs finite offsets and finite nonnegative RGB coefficients")
    return offsets.astype(np.float64, copy=False), gains.astype(np.float64, copy=False)


@lru_cache(maxsize=1)
def reference_taps():
    with np.load(REFERENCE, allow_pickle=False) as archive:
        return archive["down"], archive["up"]


@lru_cache(maxsize=512)
def axis_matrix(source, destination, offset, down, start, pool, source_start=0, full_source=None):
    axis = start + np.arange(destination)[:, None] * pool + np.arange(pool)
    full_source = source if full_source is None else full_source
    position = (2 * axis + 0.5 if down else 0.5 * axis - 0.25) + offset
    if not down:
        position = np.clip(position, 0, full_source - 1)
    position -= source_start
    low = np.floor(position).astype(int)
    fraction = position - low
    columns = np.stack((low, low + 1), axis=2)
    weights = np.stack((1 - fraction, fraction), axis=2)
    weights /= pool
    rows = np.broadcast_to(np.arange(destination)[:, None, None], columns.shape)
    keep = (weights != 0) & (columns >= 0) & (columns < source)
    matrix = csr_matrix(
        (weights[keep].astype(np.float32), (rows[keep], columns[keep])), shape=(destination, source)
    )
    return matrix


def axis_filter(image, matrix):
    return (matrix @ image.reshape(-1, image.shape[-1]).T).T.reshape(*image.shape[:-1], matrix.shape[0])


class Filter:
    def __init__(
        self,
        source,
        destination,
        offsets,
        *,
        down=False,
        start=(0, 0),
        pool=1,
        source_start=(0, 0),
        full_source=None,
    ):
        self.destination = destination
        full_source = source if full_source is None else full_source
        self.x = tuple(
            axis_matrix(
                source[1], destination[1], float(x), down, start[1], pool, source_start[1], full_source[1]
            )
            for x, _ in offsets
        )
        self.y = tuple(
            axis_matrix(
                source[0], destination[0], float(y), down, start[0], pool, source_start[0], full_source[0]
            )
            for _, y in offsets
        )

    def tap(self, image, i):
        x = axis_filter(image, self.x[i])
        return axis_filter(x.swapaxes(-2, -1), self.y[i]).swapaxes(-2, -1)

    def apply(self, image, weights):
        batch = np.broadcast_shapes(image.shape[:-2], np.shape(weights)[1:])
        result = np.zeros((*batch, *self.destination), dtype=np.float32)
        for i, weight in enumerate(weights):
            result += self.tap(image, i) * weight[..., None, None]
        return result


def downsample(image, taps, levels=LEVELS):
    """Downsample an already linearized signal. Real D1 compression is outside this model."""
    pyramid = []
    offsets, weights = taps[:, :2], taps[:, 2].astype(np.float32)
    for _ in range(levels):
        shape = image.shape[-2:]
        destination = tuple((n + 1) // 2 for n in shape)
        image = Filter(shape, destination, offsets, down=True).apply(image, weights)
        pyramid.append(image)
    return pyramid


def impulse(size, phases):
    image = np.zeros((len(phases), size, size), dtype=np.float32)
    for i, (x, y) in enumerate(phases):
        image[i, size // 2 + y, size // 2 + x] = 1
    return image


def window(size, phase, radius):
    x, y = phase
    center = size // 2
    return np.s_[center + y - radius : center + y + radius + 1, center + x - radius : center + x + radius + 1]


def reference_cascade(full_shape, pyramid, up, weights, injection):
    """Reconstruct the frozen reference used by the authoring canvas."""
    shapes = [full_shape, *(level.shape[-2:] for level in pyramid)]
    image = pyramid[-1] * injection[-1, :, None, None]
    for i in reversed(range(len(pyramid))):
        image = Filter(shapes[i + 1], shapes[i], up).apply(image, weights)
        if i:
            image += pyramid[i - 1] * injection[i - 1, :, None, None]
    return image
