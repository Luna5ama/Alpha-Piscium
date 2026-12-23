"""Fit an eight-level spatial filter from native RGB pixels and their sampling grid.

The sparse objective contains entire reconstructed impulses, not a separate directional image.
A D1 stencil acts by translating the first impulse by even numbers of full-size pixels.
We solve its nonnegative integer-grid relaxation together with the coarse injections, then
refine a small set of bilinear samples or products of two such stencils in that same metric.
"""

import math
from functools import lru_cache

import numpy as np
from scipy import sparse
from scipy.ndimage import (
    gaussian_filter,
    grey_opening,
    map_coordinates,
    maximum_filter,
    maximum_filter1d,
)
from scipy.optimize import minimize, nnls
from scipy.signal import find_peaks
from scipy.spatial import cKDTree

from bloom_dpf_fit import HELD_PHASES, coarse_target
from bloom_dpf_joint import injection_responses
from bloom_dpf_model import LEVELS, reference_taps, stage_arrays
from bloom_dpf_policy import output, spatial_readout, training_phases
from bloom_dpf_repack import pack_stage
from bloom_dpf_target import target_kernel

MAX_FACTORS = 8
DIRECT_BUDGET = 120


def check_cancelled(cancelled):
    if cancelled and cancelled():
        raise InterruptedError("Fit cancelled")


def kernel(qx, qy):
    """Positive separable prefilter and interpolator with matching odd/even moments.

    q=.25 gives linear reconstruction. q=.375 gives the six-coefficient binomial
    footprint on the full grid. The coarser pyramid is unchanged.
    """
    down, up = reference_taps()

    def prefilter(q):
        v = 1.5 + 0.5 * (q - 0.25) / q
        return [(0.0, 1.0 - q), (v, 0.5 * q), (-v, 0.5 * q)]

    def interpolator(q):
        return [(q, 0.5), (-q, 0.5)]

    def separable(x, y):
        return np.array([[i, j, f * g] for i, f in x for j, g in y])

    return (
        [separable(prefilter(qx), prefilter(qy))] + [down] * (LEVELS - 1),
        [separable(interpolator(qx), interpolator(qy))] + [up] * (LEVELS - 1),
    )


def emit_stage(stage):
    return output(stage[:, :2], np.repeat(stage[:, 2:3], 3, axis=1))


@lru_cache(maxsize=8)
def response(qx, qy, radius, outer, phase):
    return injection_responses(*kernel(qx, qy), radius, outer, [phase])


def basis_bank(qx, qy, radius, outer, phases, cancelled):
    near, far = [], []
    for phase in phases:
        check_cancelled(cancelled)
        fine, coarse, side = response(qx, qy, radius, outer, phase)
        near.append(fine[0])
        far.append(coarse[0])
    return np.stack(near), np.stack(far), side


def matrix(stamps, xy, rad):
    # columns represent translating a positive impulse response, so GLSL gathers from the opposite offset
    n = rad * 2 + 1
    k = stamps.shape[-1] // 2
    mats = []
    for stamp in stamps:
        y, x = np.nonzero(stamp != 0)
        w = stamp[y, x]
        x = x - k + rad
        y = y - k + rad
        u = x[None, :] + xy[:, 0:1] * 2
        v = y[None, :] + xy[:, 1:2] * 2
        ok = (u >= 0) & (v >= 0) & (u < n) & (v < n)
        mats.append(
            sparse.csr_matrix(
                (
                    np.broadcast_to(w, u.shape)[ok].astype(float),
                    (
                        v[ok] * n + u[ok],
                        np.broadcast_to(np.arange(len(xy))[:, None], u.shape)[ok],
                    ),
                ),
                shape=(n * n, len(xy)),
            )
        )
    return sparse.vstack(mats, format="csr")


def directions(pixels, rad=208, width=2.5):
    # Detect radial detail in *any* direction from the combined RGB intensity.
    r = pixels.shape[-1] // 2
    I = pixels.max(axis=0)
    angles = np.arange(0.0, 180.0, 0.25)
    a = np.radians(angles)
    x, y = np.cos(a)[:, None], np.sin(a)[:, None]
    span = min(rad - 2, r - 2)
    s = np.arange(8, span + 1, dtype=float)
    s = np.r_[-s[::-1], s]

    def sample(cross=0):
        return map_coordinates(I, (r + s * y + cross * x, r + s * x - cross * y), order=1)

    value = sample()
    bg = 0.5 * (sample(-width) + sample(width))
    floor = max(1e-15, float(I.max()) * 2e-5)
    contrast = np.maximum(0, (value - bg) / (value + floor))
    score = np.sum(contrast**1.5, axis=1)
    peaks = find_peaks(np.tile(score, 3), distance=12, prominence=1.3)[0]
    peaks = peaks[(peaks >= len(score)) & (peaks < 2 * len(score))] - len(score)
    strongest = sorted(peaks, key=lambda i: score[i], reverse=True)
    out = []
    for i in strongest:
        d = np.array([x[i, 0], y[i, 0]])
        mask = contrast[i] > 0.23
        if mask.sum() < 10:
            continue
        extent = np.array([np.min(s[mask]), np.max(s[mask])])
        fill = mask.sum() / (extent[1] - extent[0] + 1 - 14 * (extent[0] < 0 < extent[1]))
        out.append((float(angles[i]), d, float(score[i]), extent, round(float(fill), 3)))
    return out


def spatial_gram(pixels, qx, qy, rad, phases, cancelled, *, weight, phase_strength):
    """Normal equations for native detail, its variation by phase and the pooled outer field."""
    outer = pixels.shape[-1] // 2
    target = pixels[:, outer - rad : outer + rad + 1, outer - rad : outer + rad + 1]
    mass = pixels.sum(axis=(1, 2), dtype=np.float64)
    near, far, side = basis_bank(qx, qy, rad, outer, phases, cancelled)
    soft = 3.0e-6 * mass.max() / 3.6
    # Estimate geometry only from the input's departure from its smooth lower envelope.
    yy, xx = np.mgrid[-rad : rad + 1, -rad : rad + 1]
    dist = np.hypot(yy, xx)
    detail = np.maximum(target - grey_opening(target, size=(1, 9, 9)), 0.0)
    # Broad, slowly varying contributions are better expressed by coarser injections.
    wide = np.maximum(target - gaussian_filter(target, (0, 3, 3)), 0)
    signal = np.maximum(detail, wide).max(axis=0)
    coarse = np.maximum(target - grey_opening(target, size=(1, 17, 17)), 0.0).max(axis=0)
    high = np.maximum(signal, coarse * 0.1)
    active = (maximum_filter(high, size=3) > max(target.max() * 5e-6, soft * 0.02)) & (
        maximum_filter(signal, size=3) > np.maximum(1.0e-11, target.max(axis=0) * 0.27)
    )
    active |= dist <= 10
    # A dense arbitrary photograph must not turn into a quadratic allocation.
    if np.count_nonzero(active[::2, ::2]) > 6000:
        active &= high >= np.partition(high.ravel(), -8000)[-8000]
    active = maximum_filter(active, size=11)
    active &= dist <= rad + 1
    y, x = np.nonzero(active[::2, ::2])
    coords = np.column_stack([x - rad // 2, y - rad // 2])
    if len(coords) > 9500:
        importance = maximum_filter(high, size=9)[::2, ::2][y, x]
        indices = np.argsort(-importance, kind="stable")[:9500]
        coords = coords[indices]
    b1 = matrix(near[:, 0], coords, rad)
    h = near[:, 1:].mean(axis=0, dtype=float).reshape(LEVELS - 1, -1).T
    nphases = len(phases)
    mean = sum(b1[i * len(h) : (i + 1) * len(h)] for i in range(nphases)) / nphases
    # Reduce solve to the rows touched by the nonzero D1 support; the remaining columns stay dense.
    rows = mean.getnnz(axis=1) != 0
    stencil = mean[rows, :].tocsr()
    variation = [b1[i * len(h) : (i + 1) * len(h)][rows, :] - stencil for i in range(nphases)]
    systems = []
    t = target.reshape(3, -1).T.astype(float)
    far_target, mask = coarse_target(pixels, side, phases, 8, rad - 8)
    ydist = dist.ravel() + 1.0
    envelope = maximum_filter(t.max(axis=1).reshape(dist.shape), size=5).ravel()
    # A bright ridge and its flanks share a denominator. Dark gaps must not dominate the solve.
    scale = (soft + envelope) ** (-weight)
    scale *= np.sqrt(np.clip(ydist / 16, 0.58, 1.0))
    pooled = far.transpose(0, 2, 3, 1)[mask].astype(float)
    for chan in range(3):
        check_cancelled(cancelled)
        # A missing color contributes neither an objective nor any energy to the output.
        if mass[chan] == 0:
            systems.append(None)
            continue
        v = t[:, chan]
        sw2 = (scale / max(np.linalg.norm(v * scale), 1.0e-6 * mass[chan])) ** 2
        ww = sw2[rows]
        sys1 = stencil.T @ stencil.multiply(ww[:, None])
        if phase_strength:
            sys1 += sum(a.T @ a.multiply(ww[:, None]) for a in variation) * (phase_strength / nphases)
        cross = stencil.T @ (h[rows] * ww[:, None])
        sys2 = h.T @ (h * sw2[:, None])
        b2 = h.T @ (v * sw2)
        b1rhs = stencil.T @ (v[rows] * ww)
        ft = far_target[:, chan][mask].astype(float)
        fa = pooled
        out_weight = 0.12 / max(1e-13, ft @ ft)
        sys2 += out_weight * (fa.T @ fa)
        b2 += out_weight * (fa.T @ ft)
        gram = sparse.bmat(
            [
                [sys1, sparse.csr_matrix(cross)],
                [sparse.csr_matrix(cross.T), sparse.csr_matrix(sys2)],
            ],
            format="csr",
        )
        rhs = np.r_[b1rhs, b2]

        constant = 0.5 * ((v * v) @ sw2 + out_weight * (ft @ ft))
        systems.append((gram, rhs, constant))
    return systems, coords, mass


def integer_solution(systems, coords, mass, cancelled):
    """Diagonal scaling keeps the central highlight and faint outer pixels in the same solve."""

    def objective(u, matrix, linear, scaling, energy):
        value = matrix @ u
        gap = (u @ scaling) / energy - 1
        grad = value - linear + 0.015 * gap * scaling / energy
        return 0.5 * u @ value - linear @ u + 0.0075 * gap**2, grad

    gains = []
    for ch, system in enumerate(systems):
        check_cancelled(cancelled)
        if system is None:
            gains.append(np.zeros(len(coords) + LEVELS - 1))
            continue
        gram, rhs, _ = system
        scaling = 1 / np.maximum(np.sqrt(gram.diagonal()), 1.0e-10)
        a = sparse.diags(scaling)
        scaled = (a @ gram @ a).tocsr()
        linear = rhs * scaling

        init = np.zeros(len(rhs))
        init[-(LEVELS - 1) :] = nnls(gram[-(LEVELS - 1) :, -(LEVELS - 1) :].toarray(), rhs[-(LEVELS - 1) :])[
            0
        ]
        sol = minimize(
            objective,
            init / scaling,
            args=(scaled, linear, scaling, mass[ch]),
            jac=True,
            method="L-BFGS-B",
            bounds=[(0, None)] * len(rhs),
            options={"maxiter": 160, "ftol": 1.0e-11, "gtol": 1.0e-7},
        )
        weights = sol.x * scaling
        if weights.sum() == 0 and not np.any(rhs):
            # A distant off-axis source can be entirely outside the sampled footprint.
            weights[-1] = mass[ch]
        if not np.isfinite(weights).all() or weights.sum() <= 0:
            raise ValueError("No positive response on the requested sampling grid")
        gains.append(weights * mass[ch] / weights.sum())
    values = np.stack(gains, axis=1)
    fine = values[: len(coords)]
    keep = fine.max(axis=1) > fine.max() * 1.0e-7
    return coords[keep].astype(float), fine[keep], values[len(coords) :]


def cluster(points, weights, count):
    """Reduce a central or irregular support without changing total RGB energy."""
    if not len(points):
        return np.zeros((1, 2)), np.full((1, 3), 1.0e-10)
    if len(points) <= count:
        return points.copy(), weights.copy()
    importance = weights.max(axis=1)
    centers = points[np.argsort(-importance)[:count]].copy()
    for _ in range(8):
        ids = cKDTree(centers).query(points)[1]
        for j in range(count):
            m = ids == j
            if np.any(m):
                centers[j] = np.average(points[m], axis=0, weights=importance[m])
    present = np.unique(ids)
    return centers[present], np.array([weights[ids == k].sum(axis=0) for k in present])


def direct_budget(weights):
    """Allow dense drawings to preserve strokes even when most neighbors cannot share a tap."""
    # A bilinear sample can often represent two neighboring integer coefficients. Reserve
    # the compact budget for those pairs. Once the 90% mass footprint exceeds twice that
    # budget, allow a separate sample per additional site, bounded for arbitrary rasters.
    importance = np.sort(weights.max(axis=1))[::-1].cumsum()
    if not len(importance):
        return DIRECT_BUDGET
    sites = int(np.searchsorted(importance, 0.9 * importance[-1])) + 1
    return min(3 * DIRECT_BUDGET, max(DIRECT_BUDGET, sites - DIRECT_BUDGET))


def direct_seed(relaxed):
    """Pack collinear RGB values first. Merge the least expensive neighbors only as needed."""
    points, weights, far = relaxed
    limit = direct_budget(weights)
    mask = weights.max(axis=1) > weights.max(initial=0.0) * 1.0e-4
    # Apply the directional packing tie-breaks in sampler coordinates.
    p, w = -points[mask], weights[mask]
    if not len(p):
        return np.zeros((1, 2)), np.full((1, 3), 1.0e-10), [], far
    if len(p) > 512:
        p, w = cluster(p, w, 2 * limit)
    elif len(p) > limit:
        packed = pack_stage(output(p, w))
        if packed:
            p, w = stage_arrays(packed[0])
    while len(p) > limit:
        pairs = cKDTree(p).query_pairs(3.0, output_type="ndarray")
        if not len(pairs):
            p, w = cluster(p, w, limit)
            break
        i, j = pairs.T
        mass = w.sum(axis=1)
        dist = ((p[i] - p[j]) ** 2).sum(axis=1)
        loss = dist * mass[i] * mass[j] / (mass[i] + mass[j])
        a, b = pairs[np.argmin(loss)]
        p[a] = (p[a] * mass[a] + p[b] * mass[b]) / (mass[a] + mass[b])
        w[a] += w[b]
        p, w = np.delete(p, b, axis=0), np.delete(w, b, axis=0)
    # Integer positions sit on knots of the bilinear derivative.
    p = -p
    p += np.random.default_rng(511).uniform(-0.018, 0.018, size=p.shape)
    return p, w, [], far


def classify(pixels, radius):
    """Require coherent, extended support, not just peaks in an angular histogram."""
    rays = []
    for item in directions(pixels, radius):
        _, axis, score, ends, fill = item
        if score > 5.0 and fill > 0.45 and np.ptp(ends) * max(abs(axis)) >= 32:
            rays.append(item)
    rays = rays[:MAX_FACTORS]
    if not rays:
        return [], (0.3, 0.3)
    # A few accidental alignments in a drawing can look like long lines in a radial scan.
    # Factorize only when those lines explain most of its high-frequency signal away from the core.
    c = pixels.shape[-1] // 2
    r = min(c, radius)
    image = pixels[:, c - r : c + r + 1, c - r : c + r + 1].max(axis=0)
    detail = image - grey_opening(image, size=9)
    y, x = np.ogrid[-r : r + 1, -r : r + 1]
    detail[np.hypot(x, y) <= 8] = 0
    support = np.zeros_like(image, dtype=bool)
    for _, axis, *_ in rays:
        support |= np.abs(x * axis[1] - y * axis[0]) <= 3.5
    if detail[support].sum() <= detail.sum() * 0.5:
        return [], (0.3, 0.3)
    # Strong transverse high frequencies require more anti-aliasing on that axis.
    _, axis, score, *_ = rays[0]
    confidence = 1.0 if len(rays) == 1 else float(np.clip((score / rays[1][2] - 1) / 1.4, 0.0, 1.0))
    widths = 0.3 + confidence * (-0.03 + 0.108 * abs(axis[::-1]) ** 0.8)
    return rays, tuple(np.round(widths, 3))


def assign_rays(points, rays, radius=2.75):
    v = np.stack([d for a, d, *_ in rays], axis=0)
    along = points @ v.T
    dist = abs(points @ np.column_stack([-v[:, 1], v[:, 0]]).T)
    allowed = (dist <= 1.42) & (abs(along) >= radius)
    dist[~allowed] = 1.0e12
    return np.where(dist.min(axis=1) < 1.0e12, np.argmin(dist, axis=1), -1)


def seed_from_image(relaxed, rays):
    """Initialize a pair of spatial stencils per coherent line, including asymmetric endpoints."""
    points, weights, far = relaxed
    price = 0.98
    long_cost = 0.82
    short = 0.41
    assigned = assign_rays(points, rays)
    shapes = []
    for i, (angle, d, score, extent, fill) in enumerate(rays):
        n = np.max(abs(d))
        major = d / n
        sel = assigned == i
        if not np.any(sel):
            continue
        s = points[sel] @ d * n
        length = (extent[1] - extent[0]) * n * 0.5
        if length < 16:
            continue
        stride = np.arange(3, max(5, int(np.sqrt(length) * 1.8)))
        # Prefer a lattice near an integer displacement, avoiding repeated perpendicular blur.
        deflections = abs(np.round(stride * d[np.argmin(abs(d))] / n) - stride * d[np.argmin(abs(d))] / n)
        optimal = np.sqrt(length * long_cost / (1.25 - 0.55 * short))
        objective = np.log(stride / optimal) ** 2 + deflections**2 * 1.1
        pitch = int(stride[np.argmin(objective)])
        # A trapezoid sums to one over adjacent translates. It needs less overlap than a triangular interpolator.
        slope = np.min(abs(d)) / n
        step = price * (1.94 - 0.65 * slope)
        width = 2.0 - short
        count = max(2, int(np.ceil(width * pitch / step)))
        t = (np.arange(count) - (count - 1) * 0.5) * width * pitch / count
        ssh = np.minimum((0.5 * width - abs(t / pitch)) / (width - 1), 1.0)
        ssh = ssh / ssh.sum()
        xp = t[:, None] * major
        g = np.floor(s / pitch + 0.5).astype(int)
        keep = np.unique(g)
        keep = keep[np.abs(keep) * pitch < max(abs(extent)) * 0.5 * n + pitch * 0.35]
        if not len(keep):
            continue
        lw = np.array([weights[sel][g == k].sum(axis=0) for k in keep])
        hi = lw.max()
        at = np.any(lw > np.maximum(1e-9, hi * 1e-5), axis=1)
        keep = keep[at]
        lw = lw[at]
        if not len(lw):
            continue
        lp = keep[:, None] * pitch * major
        shapes.append((angle, xp, np.repeat(ssh[:, None], 3, axis=1), lp, lw))
    sel = (assigned < 0) & (np.linalg.norm(points, axis=1) < 6.0)
    dp, dw = cluster(points[sel], weights[sel], 12)
    dp += np.random.default_rng(511).uniform(-0.016, 0.016, size=dp.shape)
    if not shapes:
        return direct_seed(relaxed)
    return dp, dw, shapes, far


def flatten(seed):
    dp, dw, parts, far = seed
    entries = [np.column_stack([dp, dw])]
    start = len(dp)
    spans = []
    pairs = [np.column_stack((np.arange(len(dp)), np.zeros(len(dp), int) - 1))]
    for a, p, w, q, k in parts:
        entries.extend([np.column_stack([p, w]), np.column_stack([q, k])])
        short = slice(start, start + len(p))
        long = slice(short.stop, short.stop + len(q))
        spans.append((a, short, long))
        pairs.append(np.mgrid[short, long].reshape(2, -1).T)
        start = long.stop
    return np.vstack(entries), far, spans, np.vstack(pairs)


def tap_ease(position):
    # Keep interpolation exactly bilinear. The solver parameterization gives a stationary tangent at texel centers.
    t = position - np.rint(position)
    u = np.minimum(abs(t) / 0.035, 1.0)
    return position + t * (u * (2 - u) - 1), u * (4.0 - 3.0 * u)


def expand(z, i, j):
    pos = np.vstack([z[:, :2], np.zeros((1, 2))])
    mass = np.vstack([z[:, 2:], np.ones((1, 3))])
    xy = np.floor(pos).astype(np.int32)
    frac = pos - xy
    centers = xy[i] + xy[j]
    a, b = frac[i], frac[j]
    # Two translated bilinear footprints combine into a 3x3 separable footprint.
    c = (1 - a) * (1 - b)
    e = a * b
    coeff = np.stack([c, 1 - c - e, e], axis=2)
    w = mass[i] * mass[j]
    return centers, coeff, w, mass, a, b


def optimize(seed, systems, coords, mass, *, steps, cancelled, progress):
    """Move every 2D offset and RGB weight jointly against the reconstructed point response."""
    strength = 3.0
    scale_coord = 0.65
    z0, far0, spans, pairs = flatten(seed)
    i, j = pairs.T
    count = len(z0)
    N = len(coords)
    # Include the extrema of every allowed pair, both 1.15-texel trust regions and the bilinear footprint.
    initial = np.vstack([z0[:, :2], np.zeros((1, 2))])
    size = int(np.ceil(max(abs(coords).max(), abs(initial[i] + initial[j]).max()))) + 6
    lookup = np.full((size * 2 + 1, size * 2 + 1), N, dtype=np.int32)
    lookup[coords[:, 1] + size, coords[:, 0] + size] = np.arange(N)
    offsets = np.arange(3)
    scale = z0.copy()
    scale[:, :2] = scale_coord
    scale[:, 2:] = np.maximum(scale[:, 2:].max(axis=1, keepdims=True), 0.000001)
    # Equalize short and long filter parameters, so weak continuations still receive a useful gradient.
    for a, small, long in spans:
        scale[small, 2:] = np.maximum(scale[small, 2:], scale[small, 2:].max() * 0.38)
        scale[small, :2] *= 0.5
        scale[long, 2:] = np.maximum(scale[long, 2:], maximum_filter1d(scale[long, 2:], 3, axis=0) * 0.34)
    nfar = far0.size
    v0 = np.r_[(z0 / scale).ravel(), np.ones(nfar)]
    lower = np.zeros_like(z0)
    upper = np.full_like(z0, np.inf)
    lower[:, :2] = z0[:, :2] - 1.15
    upper[:, :2] = z0[:, :2] + 1.15
    bounds = list(
        zip(
            np.r_[(lower / scale).ravel(), np.zeros(nfar)],
            np.r_[(upper / scale).ravel(), np.full(nfar, np.inf)],
        )
    )
    far_scale = np.maximum(far0, 0.001)
    v0[-nfar:] = (far0 / far_scale).ravel()

    def unpack(u):
        z = u[:-nfar].reshape(-1, 5) * scale
        z[:, :2], gradient = tap_ease(z[:, :2])
        return z, u[-nfar:].reshape(far0.shape) * far_scale, gradient

    def loss(u):
        check_cancelled(cancelled)
        z, far, der = unpack(u)
        centers, k, w, rgb, a, b = expand(z, i, j)
        ids = lookup[
            size + centers[:, 1, None, None] + offsets[None, :, None],
            size + centers[:, 0, None, None] + offsets[None, None, :],
        ]
        coef = k[:, 0, None, :] * k[:, 1, :, None]
        scatter = coef[:, :, :, None] * w[:, None, None, :]
        f = 0.0
        G = np.zeros((N + 1, 3))
        GF = np.zeros_like(far0)
        for ch, system in enumerate(systems):
            if system is None:
                continue
            mat, rhs, _ = system
            m = mass[ch]
            h = np.bincount(ids.ravel(), weights=scatter[..., ch].ravel(), minlength=N + 1)
            H = np.r_[h[:N], far[:, ch]]
            y = mat @ H
            delta = H.sum() / m - 1
            g = y - rhs + strength * delta / m
            f += 0.5 * (y @ H + strength * delta**2) - rhs @ H
            G[:-1, ch] = g[:N]
            GF[:, ch] = g[N:]
            # Out-of-support leak is a smooth, nonnegative penalty, including loss at the precision boundary.
            G[-1, ch] = 0.05 / m
            f += G[-1, ch] * h[-1]
        e = G[ids]
        gw = np.einsum("phwc,phw->pc", e, coef)
        gcoef = np.einsum("phwc,pc->phw", e, w)
        gk = np.stack(
            [
                np.einsum("phw,ph->pw", gcoef, k[:, 1, :]),
                np.einsum("phw,pw->ph", gcoef, k[:, 0, :]),
            ],
            axis=1,
        )
        g1 = gk[:, :, 1] - gk[:, :, 0]
        g2 = gk[:, :, 2] - gk[:, :, 1]

        def sumby(idx, v):
            return np.stack(
                [np.bincount(idx, col, minlength=count + 1)[:count] for col in v.T],
                axis=1,
            )

        grad = sumby(i, np.column_stack((g1 * (1 - b) + g2 * b, gw * rgb[j])))
        m1 = j >= 0
        grad += sumby(j[m1], np.column_stack((g1 * (1 - a) + g2 * a, gw * rgb[i]))[m1])
        grad[:, :2] *= der
        return f, np.r_[(grad * scale).ravel(), (GF * far_scale).ravel()]

    constant = sum(term[2] for term in systems if term is not None)
    iteration = 0

    def report(intermediate_result):
        nonlocal iteration
        iteration += 1
        if progress and (iteration == 1 or iteration % 10 == 0):
            progress(iteration, float(intermediate_result.fun + constant))

    sol = minimize(
        loss,
        v0,
        jac=True,
        callback=report,
        method="L-BFGS-B",
        bounds=bounds,
        options={
            "maxiter": steps,
            "maxcor": 25,
            "ftol": 1.0e-11,
            "gtol": 1.0e-8,
            "maxls": 45,
        },
    )
    sol.fun += constant
    z, far, _ = unpack(sol.x)
    rgb = np.vstack([z[:, 2:], np.ones((1, 3))])
    total = (rgb[i] * rgb[j]).sum(axis=0) + far.sum(axis=0)
    if np.any(total[mass > 0] <= 0) or not np.isfinite(total).all():
        raise ValueError("No finite positive RGB reconstruction")
    dc = np.divide(mass, total, out=np.zeros_like(mass), where=mass > 0)
    fts = []
    for a, small, long in spans:
        g = z[small, 2:].sum(axis=0)
        g = np.where(g > 0, g, 1.0)
        fts.append(
            {
                "angle": a,
                "level": 1,
                "short": output(-z[small, :2], z[small, 2:] / g),
                "long": output(-z[long, :2], z[long, 2:] * g * dc),
            }
        )
    direct = z[: len(seed[0])]
    return (
        [output(-direct[:, :2], direct[:, 2:] * dc)] + [output(np.zeros((1, 2)), g[None] * dc) for g in far],
        fts,
        sol,
    )


def fit_kernel(target, *, radius=160, outer_radius=768, progress=None, cancelled=None):
    """Fit the canonical raster. Authorship, filename and lobe metadata never enter the solve."""
    check_cancelled(cancelled)
    if radius < 1 or outer_radius < radius + 8:
        raise ValueError("The outer canvas must contain the detail window and its filter support")
    # Leave room for the perimeter of an elongated response beyond the preview window.
    radius = min((outer_radius - 8) // 2 * 2, 2 * math.ceil(max(radius, outer_radius * 0.27) / 2))
    pixels = target_kernel(target, outer_radius)
    if not np.isfinite(pixels).all() or not pixels.any():
        raise ValueError("The sampled RGB kernel must contain finite, nonzero energy")
    rays, widths = classify(pixels, radius)
    phases = training_phases(LEVELS, HELD_PHASES)
    systems, coords, mass = spatial_gram(
        pixels,
        *widths,
        radius,
        phases,
        cancelled,
        weight=0.61 if rays else 0.35,
        phase_strength=1.65 if rays else 0.85,
    )
    relaxed = integer_solution(systems, coords, mass, cancelled)
    if rays and len(relaxed[0]):
        seed = seed_from_image(relaxed, rays)
    else:
        seed = direct_seed(relaxed)
    check_cancelled(cancelled)
    steps = 500 if seed[2] else 350
    inj, features, solver = optimize(
        seed, systems, coords, mass, steps=steps, cancelled=cancelled, progress=progress
    )
    down, up = kernel(*widths)
    result = {
        "topology": "factorized-stencil" if features else "filtered-injection",
        "levels": LEVELS,
        "depth": LEVELS,
        "training_phases": phases,
        "outer_radius": outer_radius,
        "fine_radius": radius,
        "downsample": list(map(emit_stage, down)),
        "upsample": list(map(emit_stage, up)),
        "injection": inj,
        "features": features,
        "d1_execution": "inline",
        "recipe": target.resolved(),
        "recipe_sha256": target.digest(),
        "raster_sha256": target.digest(),
        "solver": "Spatial DPF · RGB impulse response",
        "target_mass_rgb": mass.tolist(),
        "iterations": int(solver.nit),
        "iteration_limit": steps,
        "converged": bool(solver.success),
        "loss": float(solver.fun),
    }
    return spatial_readout(target, result, cancelled=cancelled)
