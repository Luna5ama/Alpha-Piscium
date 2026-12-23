"""Fit the complete authored response with a cost-bounded spatial DPF chain."""

import math

import numpy as np

import bloom_dpf_joint as joint
from bloom_dpf_joint import Carrier, JointDPF


def output(p, w):
    return {"offsets": p.tolist(), "rgb_weights": w.tolist()}


def decode_fit(data, mass):
    # Reconstruction multiplies normalized gains by the original per-channel mass.
    # Skip normalization in absent channels so their zero gains remain finite.
    divisor = np.where(mass > 0, mass, 1.0)
    d, dw = joint.arrays(data["downsample"])
    u, uw = joint.arrays(data["upsample"])
    p, w = joint.arrays(data["injection"])
    result = d + u, dw + uw, [np.round(a, 9) for a in p], [a / divisor for a in w]
    if data.get("features"):
        branches = []
        for branch in data["features"]:
            short, sw = joint.arrays([branch["short"]])
            long, lw = joint.arrays([branch["long"]])
            level = branch.get("level", 1)
            if level not in (1, 2) or level >= len(p):
                raise ValueError("Directional carrier level is outside the reconstruction chain")
            branches.append(Carrier(branch["angle"], level, short[0], sw[0], long[0], lw[0] / divisor))
        result += (branches,)
    return result


def training_phases(depth, held):
    """Reserve the validation phases before choosing one complete block of D1 parities."""
    period = 2**depth
    excluded = {(x % period, y % period) for x, y in held}
    anchors = [(x, y) for y in range(0, period // 4, 4) for x in range(0, period // 4, 4)]
    for index in np.random.default_rng(651894).permutation(len(anchors)):
        x, y = anchors[index]
        block = [(x + dx, y + dy) for dy in range(2) for dx in range(2)]
        if excluded.isdisjoint(block):
            return block
    raise ValueError("The fit geometry has no unused phase block")


def cost(fit):
    reads = 0.0
    for i, (down, up, inject) in enumerate(
        zip(fit["downsample"], fit["upsample"], fit["injection"], strict=True)
    ):
        reads += len(up["offsets"]) / 4**i
        reads += (len(down["offsets"]) + (len(inject["offsets"]) if i + 1 < fit["levels"] else 0)) / 4 ** (
            i + 1
        )
    for branch in fit.get("features", ()):
        reads += sum(len(branch[k]["offsets"]) for k in ("long", "short")) / 4 ** branch.get("level", 1)
    return reads


def spatial_readout(recipe, selected, *, cancelled=None):
    from bloom_dpf_fit import HELD_PHASES

    depth = selected["levels"]
    radius = selected["fine_radius"]
    outer = selected["outer_radius"]
    metrics, phases, fine, pooled = [], [], [], []
    for phase in HELD_PHASES:
        if cancelled and cancelled():
            raise InterruptedError("Fit cancelled")
        model = JointDPF(recipe, depth, radius, outer, [phase])
        p, w, ip, iw, *extra = decode_fit(selected, model.mass)
        image, far = model.predict(p, w, (ip, iw), features=extra[0] if extra else ())
        fine.append(image[model.regions[0]].copy())
        pooled.append(far[0])
        metrics.extend(model.metrics(image, far))
        phases.append(model.phases[0])
    selected.update(
        simulation_side=model.side,
        outer_pool=model.pool,
        holdout_phases=phases,
        holdout=metrics,
        weighted_bilinear_fetches_per_full_res_pixel=cost(selected),
    )
    return selected, {
        "fine": np.stack(fine),
        "pooled": np.stack(pooled),
        "phases": phases,
        "side": model.side,
        "pool": model.pool,
    }


def fit_spatial_recipe(recipe, *, radius=None, outer_radius=None, progress=None, cancelled=None):
    from bloom_dpf_geometry import fit_kernel
    from bloom_dpf_target import RasterTarget, target_kernel

    if outer_radius is None:
        if isinstance(recipe, RasterTarget):
            h, w = recipe.pixels.shape[1:]
            x, y = recipe.origin
            # Cover the entire footprint of every source pixel, including fractional origins.
            half_extent = max(x + 0.5, y + 0.5, w - x - 0.5, h - y - 0.5) * recipe.pixel_size
            outer_radius = max(768, math.ceil(half_extent - 0.5))
        else:
            outer_radius = math.ceil(768 * max(1, recipe.size))
    if radius is None:
        radius = math.ceil(160 * max(1, recipe.size))
    target = recipe if isinstance(recipe, RasterTarget) else RasterTarget(target_kernel(recipe, outer_radius))
    fitted, images = fit_kernel(
        target,
        radius=radius,
        outer_radius=outer_radius,
        progress=progress,
        cancelled=cancelled,
    )
    fitted.update(recipe=recipe.resolved(), recipe_sha256=recipe.digest())
    return fitted, images
