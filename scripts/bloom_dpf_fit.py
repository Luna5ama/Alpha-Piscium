"""Fit one RGB Bloom target to the output of a sparse multilevel cascade."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from bloom_dpf_model import LEVELS, axis_filter, stage_arrays
from bloom_dpf_target import (
    BUILTIN_PRESETS,
    Recipe,
)

HELD_PHASES = ((-117, 3), (-64, -96), (11, 64), (90, -125))


def relative_l2(error, target):
    """A region without target energy has no relative scale."""
    norm = np.linalg.norm(target)
    return float(np.linalg.norm(error) / norm) if norm else None


def measure(
    output, target, pooled, pooled_target, outer_mask, regions, phases, radius, pool, size, shape_limit
):
    axes = np.arange(-radius, radius + 1)
    yy, xx = np.meshgrid(axes, axes, indexing="ij")
    distance = np.hypot(xx, yy)
    masks = {
        "core": distance <= 6 * size,
        "shape_scale": (distance > 6 * size) & (distance <= shape_limit),
        "outer": distance > shape_limit,
    }
    entries = []
    for i, (region, phase) in enumerate(zip(regions, phases, strict=True)):
        cropped = output[region]
        error = cropped - target
        entry = {
            "phase": phase,
            "relative_l2": relative_l2(error, target),
            "mass_rgb": (pooled[i].sum(axis=(1, 2), dtype=np.float64) * pool**2).tolist(),
        }
        for name, mask in masks.items():
            entry[name + "_relative_l2"] = relative_l2(error[:, mask], target[:, mask])
        mask = outer_mask[i]
        pred, expected = pooled[i][:, mask], pooled_target[i][:, mask]
        entry["pooled_outer_relative_l2"] = relative_l2(pred - expected, expected)
        entry["outer_mass_rgb"] = (pred.sum(axis=1, dtype=np.float64) * pool**2).tolist()
        entry["outer_target_mass_rgb"] = (expected.sum(axis=1, dtype=np.float64) * pool**2).tolist()
        centroid = np.stack([(cropped * a).sum(axis=(1, 2), dtype=np.float64) for a in (xx, yy)], axis=1)
        entry["centroid_rgb_xy_in_fine_window"] = (
            centroid / np.maximum(cropped.sum(axis=(1, 2))[:, None], 1e-20)
        ).tolist()
        entries.append(entry)
    return entries


def readout_geometry(side, phases, radius):
    center = side // 2
    x, y = np.asarray(phases).T
    lo_x, lo_y = int(min(x)) - radius, int(min(y)) - radius
    shape = (int(max(y)) + radius - lo_y + 1, int(max(x)) + radius - lo_x + 1)
    start = (center + lo_y, center + lo_x)
    regions = [
        (
            i,
            slice(None),
            slice(v - lo_y - radius, v - lo_y + radius + 1),
            slice(u - lo_x - radius, u - lo_x + radius + 1),
        )
        for i, (u, v) in enumerate(phases)
    ]
    return (start, shape), regions


def coarse_target(target, side, phases, pool, inner_radius):
    radius = target.shape[-1] // 2
    axis = np.arange(2 * radius + 1)
    coarse = np.arange(side // pool) * pool + (pool - 1) * 0.5 - side // 2
    images, masks = [], []
    for x, y in phases:
        matrices = [
            csr_matrix(
                (
                    np.full(len(axis), 1 / pool, dtype=np.float32),
                    ((side // 2 + shift - radius + axis) // pool, axis),
                ),
                shape=(side // pool, len(axis)),
            )
            for shift in (x, y)
        ]
        horizontal = axis_filter(target, matrices[0])
        images.append(axis_filter(horizontal.swapaxes(-2, -1), matrices[1]).swapaxes(-2, -1))
        dx, dy = coarse - x, coarse - y
        masks.append(
            (np.hypot(dx[None, :], dy[:, None]) > inner_radius)
            & (np.maximum(np.abs(dx[None, :]), np.abs(dy[:, None])) < radius - pool)
        )
    return np.stack(images), np.stack(masks)


MAX_INJECTION_TAPS = 1024


def shader_coefficients(recipe, fitted):
    """Emit stage taps for the filtered-injection shader consumer."""
    if fitted["recipe_sha256"] != recipe.digest():
        raise ValueError("Fit coefficients belong to a different recipe")
    topology = fitted["topology"]
    if topology not in ("filtered-injection", "differentiable-stencil", "factorized-stencil"):
        raise ValueError("Unsupported DPF topology")
    features = fitted.get("features", ())
    if bool(features) != (topology == "factorized-stencil") or len(features) > 8:
        raise ValueError("A factorized DPF fit requires one to eight carriers")
    for name in ("downsample", "upsample", "injection"):
        if len(fitted[name]) != LEVELS:
            raise ValueError(f"Bloom requires {LEVELS} stages in {name}")
        for stage in fitted[name]:
            stage_arrays(stage)
    for feature in features:
        stage_arrays(feature["short"])
        stage_arrays(feature["long"])
    if fitted.get("d0_injection"):
        raise ValueError("This runtime only supports half-resolution injection")
    default_execution = "inline" if fitted.get("exact_d1_repack") else "shared"
    d1_execution = fitted.get("d1_execution", default_execution)
    if d1_execution not in ("shared", "inline"):
        raise ValueError("Unsupported D1 execution for this DPF topology")

    def vec2(offset):
        x, y = offset
        return f"vec2({x:.9f}, {-y:.9f})"

    def vec3(rgb):
        return "vec3(" + ", ".join(f"{v:.9f}" for v in rgb) + ")"

    def filter_lines(stage):
        return [
            f"    value += bloom_sample(center + {vec2(xy)}, tile) * {vec3(rgb)};"
            for xy, rgb in zip(stage["offsets"], stage["rgb_weights"], strict=True)
        ]

    def load_lines(pairs):
        code = ["    switch (gl_LocalInvocationIndex) {"]
        for lane in range(min(len(pairs), 32)):
            code.append(f"        case {lane}u:")
            for i in range(lane, len(pairs), 32):
                xy, rgb = pairs[i]
                code.extend(
                    [
                        f"            bloom_injectionOffsets[{i}] = {vec2(xy)};",
                        f"            bloom_injectionWeights[{i}] = {vec3(rgb)};",
                    ]
                )
            code.append("            break;")
        return [*code, "    }", "    barrier();"]

    def inline_samples(pairs, feature=None, raw_fn="bloom_sampleRaw"):
        lines = []
        for first in range(0, len(pairs), 32):
            group = pairs[first : first + 32]
            lo = min(x for (x, _), _ in group), max(y for (_, y), _ in group)
            hi = max(x for (x, _), _ in group), min(y for (_, y), _ in group)
            lines.extend(
                [
                    f"    if (all(greaterThanEqual(center + {vec2(lo)}, vec2(0.5))) &&",
                    f"        all(lessThanEqual(center + {vec2(hi)}, tile.zw - 0.5))) {{",
                ]
            )
            for xy, rgb in group:
                pos = f"(center + {vec2(xy)})"
                if feature is None:
                    sample = f"transient_bloomRaw_sample(BloomInteriorTexel(tile.xy + {pos})).rgb"
                else:
                    sample = f"bloom_featureSample(BloomInteriorTexel({pos}), {feature})"
                lines.append(f"        value += {sample} * {vec3(rgb)};")
            lines.append("    } else {")
            for xy, rgb in group:
                pos = f"center + {vec2(xy)}"
                if feature is None:
                    sample = f"{raw_fn}({pos}, tile)"
                else:
                    sample = f"bloom_featureSampleEdge({pos}, tile.zw, {feature})"
                lines.append(f"        value += {sample} * {vec3(rgb)};")
            lines.append("    }")
        return lines

    lines = ["// Bloom DPF recipe " + recipe.digest()]
    feature_levels = [f.get("level", 1) for f in features]
    if any(level not in (1, 2) or level >= len(fitted["injection"]) for level in feature_levels):
        raise ValueError("Directional carrier level is outside the reconstruction chain")
    if features:
        lines.append(f"#define BLOOM_DPF_FEATURE_COUNT {len(features)}")
        if len(features) > 5:
            lines.extend(
                [
                    f"#if BLOOM_DPF_RUNTIME_MAX_CARRIERS < {len(features)}",
                    "#error Insufficient intermediate images for this Bloom kernel.",
                    "#endif",
                ]
            )
        d2_mask = sum(1 << index for index, level in enumerate(feature_levels) if level == 2)
        if d2_mask:
            lines.extend(
                [
                    "#if BLOOM_DPF_RUNTIME_CARRIER_LEVELS != 1",
                    "#error D2 Bloom carriers require a level-aware Bloom shader runtime.",
                    "#endif",
                    f"#define BLOOM_DPF_D2_MASK {d2_mask}",
                    "#if defined(BLOOM_DOWNSAMPLE) && (BLOOM_PASS == 2 || BLOOM_PASS == 3)",
                ]
            )
        else:
            lines.append("#if defined(BLOOM_DOWNSAMPLE) && BLOOM_PASS == 2")
        lines.extend(
            ["vec3 bloom_dpfFeature(vec2 center, vec4 tile, int feature) {", "    vec3 value = vec3(0.0);"]
        )
        for index, branch in enumerate(features):
            if d2_mask:
                lines.append(f"#if BLOOM_PASS == {feature_levels[index] + 1}")
            lines.append(f"    if (feature == {index}) {{")
            stage = branch["short"]
            short = list(zip(stage["offsets"], stage["rgb_weights"], strict=True))
            samples = (
                inline_samples(short, raw_fn="bloom_sample")
                if d1_execution == "inline"
                else filter_lines(stage)
            )
            lines.extend("    " + line for line in samples)
            lines.append("    }")
            if d2_mask:
                lines.append("#endif")
        lines.extend(["    return value;", "}", "#endif"])
    lines.extend(
        [
            "vec3 bloom_filter(vec2 center, vec4 tile) {",
            "    vec3 value = vec3(0.0);",
            "#ifdef BLOOM_DOWNSAMPLE",
        ]
    )
    down = fitted["downsample"]
    if all(stage == down[0] for stage in down[1:]):
        lines.extend(filter_lines(down[0]))
    else:
        for level, stage in enumerate(down, 1):
            lines.append(f"#{'if' if level == 1 else 'elif'} BLOOM_PASS == {level}")
            lines.extend(filter_lines(stage))
        lines.append("#endif")
    lines.append("#else")
    for level, stage in enumerate(fitted["upsample"], 1):
        lines.append(f"#{'if' if level == 1 else 'elif'} BLOOM_PASS == {level}")
        lines.extend(filter_lines(stage))
    lines.extend(["#endif", "#endif", "    return value;", "}", ""])

    injection = fitted["injection"]
    for level, stage in enumerate(injection[:-1], 2):
        slots = [index for index, d in enumerate(feature_levels) if d == level - 1]
        stages = (stage, *(features[index]["long"] for index in slots))
        groups = [list(zip(s["offsets"], s["rgb_weights"], strict=True)) for s in stages]
        pairs = [pair for group in groups for pair in group]
        lines.append(f"#{'if' if level == 2 else 'elif'} !defined(BLOOM_DOWNSAMPLE) && BLOOM_PASS == {level}")
        if len(pairs) > MAX_INJECTION_TAPS:
            raise ValueError("An injection stage exceeds the shader's shared tap capacity")
        if d1_execution == "inline" and level == 2 and pairs:
            lines.extend(
                [
                    "void bloom_prepareInjection() {}",
                    "vec3 bloom_injection(vec2 center, vec4 tile) {",
                    "    vec3 value = vec3(0.0);",
                ]
            )
            lines.extend(inline_samples(groups[0]))
            for slot, group in zip(slots, groups[1:], strict=True):
                lines.extend(inline_samples(group, slot))
            lines.extend(["    return value;", "}"])
            continue
        if len(pairs) == 1:
            xy, rgb = pairs[0]
            lines.extend(
                [
                    "void bloom_prepareInjection() {}",
                    "vec3 bloom_injection(vec2 center, vec4 tile) {",
                    f"    return bloom_sampleRaw(center + {vec2(xy)}, tile) * {vec3(rgb)};",
                    "}",
                ]
            )
            continue
        lines.extend(
            [
                f"const int bloom_injectionCount = {len(pairs)};",
                "shared vec2 bloom_injectionOffsets[bloom_injectionCount];",
                "shared vec3 bloom_injectionWeights[bloom_injectionCount];",
                "void bloom_prepareInjection() {",
                *load_lines(pairs),
                "}",
                "vec3 bloom_injection(vec2 center, vec4 tile) {",
                "    vec3 value = vec3(0.0);",
            ]
        )
        if len(groups) > 1:
            lo = min(x for (x, _), _ in pairs), max(y for (_, y), _ in pairs)
            hi = max(x for (x, _), _ in pairs), min(y for (_, y), _ in pairs)
            lines.extend(
                [
                    f"    if (all(greaterThanEqual(center + {vec2(lo)}, vec2(0.5))) &&",
                    f"        all(lessThanEqual(center + {vec2(hi)}, tile.zw - 0.5))) {{",
                ]
            )
            for interior in (True, False):
                indent = "        " if interior else "    "
                begin = 0
                for group, taps in enumerate(groups):
                    end = begin + len(taps)
                    if group == 0:
                        fetch = (
                            "transient_bloomRaw_sample((tile.xy + pos) * uval_mainImageSizeRcp).rgb"
                            if interior
                            else "bloom_sampleRaw(pos, tile)"
                        )
                    else:
                        slot = slots[group - 1]
                        fetch = (
                            f"bloom_featureSample(pos * uval_mainImageSizeRcp, {slot})"
                            if interior
                            else f"bloom_featureSampleEdge(pos, tile.zw, {slot})"
                        )
                    lines.extend(
                        [
                            f"{indent}for (int i = {begin}; i < {end}; ++i) {{",
                            f"{indent}    vec2 pos = center + bloom_injectionOffsets[i];",
                            f"{indent}    value += {fetch} * bloom_injectionWeights[i];",
                            f"{indent}}}",
                        ]
                    )
                    begin = end
                if interior:
                    lines.extend(["        return value;", "    }"])
        elif level == 2:
            lo = (min(x for (x, _), _ in pairs), max(y for (_, y), _ in pairs))
            hi = (max(x for (x, _), _ in pairs), min(y for (_, y), _ in pairs))
            lines.extend(
                [
                    f"    if (all(greaterThanEqual(center + {vec2(lo)}, vec2(0.5))) &&",
                    f"        all(lessThanEqual(center + {vec2(hi)}, tile.zw - 0.5))) {{",
                    "        for (int i = 0; i < bloom_injectionCount; ++i) {",
                    "            vec2 uv = (tile.xy + (center + bloom_injectionOffsets[i])) * uval_mainImageSizeRcp;",
                    "            value += transient_bloomRaw_sample(uv).rgb * bloom_injectionWeights[i];",
                    "        }",
                    "        return value;",
                    "    }",
                    "    for (int i = 0; i < bloom_injectionCount; ++i) {",
                    "        vec2 p = center + bloom_injectionOffsets[i];",
                    "        vec2 texel = clamp(p, vec2(0.5), tile.zw - 0.5);",
                    "        vec2 coverage = max(1.0 - abs(p - texel), 0.0);",
                    "        vec2 uv = (tile.xy + texel) * uval_mainImageSizeRcp;",
                    "        value += transient_bloomRaw_sample(uv).rgb * (coverage.x * coverage.y) * bloom_injectionWeights[i];",
                    "    }",
                ]
            )
        else:
            lines.extend(
                [
                    "    for (int i = 0; i < bloom_injectionCount; ++i) {",
                    "        value += bloom_sampleRaw(center + bloom_injectionOffsets[i], tile) * bloom_injectionWeights[i];",
                    "    }",
                ]
            )
        lines.extend(["    return value;", "}"])
    lines.append("#endif")
    deepest = injection[-1]
    if deepest["offsets"] != [[0.0, 0.0]]:
        raise ValueError("The deepest injection must be a single center tap")
    lines.extend(
        [
            "#ifdef BLOOM_FIRST_UPSAMPLE",
            f"const vec3 bloom_deepestWeight = {vec3(deepest['rgb_weights'][0])};",
            "#endif",
            "",
        ]
    )
    return "\n".join(lines).replace("-0.000000000", "0.000000000")


KERNEL_INPUTS = Path(__file__).with_name("assets") / "bloom-dpf-kernels.json"


def kernel_rows(stage):
    return [
        [round(v, 9) for v in (*xy, *rgb)]
        for xy, rgb in zip(stage["offsets"], stage["rgb_weights"], strict=True)
    ]


def write_kernel_inputs(path, kernels):
    compact = lambda x: json.dumps(x, separators=(",", ":"), allow_nan=False)
    lines = ["{", f'  "downsample":{compact(kernels["downsample"])},', '  "presets":{']
    for i, (name, preset) in enumerate(kernels["presets"].items()):
        if i:
            lines[-1] += ","
        lines.extend(
            [
                f'    "{name}":{{',
                f'      "status":{compact(preset["status"])},',
                f'      "recipe_sha256":{compact(preset["recipe_sha256"])},',
            ]
        )
        if "d1_execution" in preset:
            lines.append(f'      "d1_execution":{compact(preset["d1_execution"])},')
        if "topology" in preset:
            lines.append(f'      "topology":{compact(preset["topology"])},')
            lines.append(f'      "downsample":{compact(preset["downsample"])},')
            if "features" in preset:
                lines.append(f'      "features":{compact(preset["features"])},')
        for j, kind in enumerate(("upsample", "injection")):
            lines.append(f'      "{kind}":[')
            rows = preset[kind]
            lines.extend(
                "        " + compact(stage) + ("," if level + 1 < len(rows) else "")
                for level, stage in enumerate(rows)
            )
            lines.append("      ]" + ("," if j == 0 else ""))
        lines.append("    }")
    lines.extend(["  }", "}", ""])
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def select_kernel_fit(kernels, fit):
    name = fit["recipe"]["preset"]
    if name not in BUILTIN_PRESETS.values():
        raise ValueError("Only built-in preset fits can be selected")
    if fit.get("d0_injection"):
        raise ValueError("Built-in kernels use half-resolution reconstruction")
    shader_coefficients(Recipe(name), fit)
    entry = {
        "status": "fitted candidate",
        "recipe_sha256": fit["recipe_sha256"],
        **{kind: [kernel_rows(stage) for stage in fit[kind]] for kind in ("upsample", "injection")},
    }
    downsample = [kernel_rows(stage) for stage in fit["downsample"]]
    if fit["topology"] != "filtered-injection" or any(rows != kernels["downsample"] for rows in downsample):
        entry.update(topology=fit["topology"], downsample=downsample)
    if fit.get("d1_execution") == "inline":
        entry["d1_execution"] = "inline"
    if fit.get("features"):
        entry["features"] = [
            dict(
                angle=branch["angle"],
                short=kernel_rows(branch["short"]),
                long=kernel_rows(branch["long"]),
                **({"level": branch["level"]} if "level" in branch else {}),
            )
            for branch in fit["features"]
        ]
    kernels["presets"][name] = entry


def normalize_preset(fit):
    """Fold the full constant-field response into the last upsample, after fitting."""
    def mass(stage):
        return stage_arrays(stage)[1].sum(axis=0)

    down, up, injection = (fit[key] for key in ("downsample", "upsample", "injection"))
    if not len(down) == len(up) == len(injection) == LEVELS:
        raise ValueError("Incomplete downsample, upsample or injection chain")
    weights = [mass(stage) for stage in injection]
    for feature in fit.get("features", ()):
        level = feature.get("level", 1)
        if level not in (1, 2):
            raise ValueError("Unsupported carrier level")
        weights[level - 1] += mass(feature["short"]) * mass(feature["long"])

    # Each injected path passes through all finer levels in both directions.
    response = np.zeros(3)
    for d, u, w in reversed(list(zip(down, up, weights, strict=True))):
        response = (response + w) * mass(d) * mass(u)
    if not np.isfinite(response).all() or np.any(response <= 0):
        raise ValueError("Built-in Bloom kernels need positive finite RGB response")
    up[0]["rgb_weights"] = (stage_arrays(up[0])[1] / response).tolist()


# B calibration in stops, relative to unit DC. Keep directional detail at this gain.
PRESET_EV = {"horizontal-streak": -0.687, "camera-six": -0.244, "user-8": -1.062,
             "digits-67": -1.182, "trollface": -0.497}


def balance_preset(name, fit, standard):
    normalize_preset(fit)
    final = fit["upsample"][0]
    weights = stage_arrays(final)[1] * np.exp2(PRESET_EV[name])
    final["rgb_weights"] = weights.tolist()
    if name not in ("horizontal-streak", "camera-six", "user-8"):
        return

    # Match the broad D5–D8 pedestal after the final gain. Add neutral light
    # without changing the RGB differences, taps or D1–D4 reconstruction.
    gain = weights.sum(axis=0)
    for layer, reference in zip(fit["injection"][4:], standard["injection"][4:], strict=True):
        if layer["offsets"] != [[0, 0]] or len(reference) != 1 or reference[0][:2] != [0, 0]:
            raise ValueError("The Bloom tail requires one centered injection per level")
        rgb = stage_arrays(layer)[1]
        target = 0.56 * np.mean(reference[0][2:])
        extra = max(0.0, target - np.mean(rgb * gain))
        layer["rgb_weights"] = (rgb + extra / gain).tolist()


def write_shader_kernels(output, kernels):
    """Generate the runtime tables from the explicit coefficient selection."""

    def stage(rows):
        return {"offsets": [row[:2] for row in rows], "rgb_weights": [row[2:] for row in rows]}

    presets = kernels["presets"]
    if set(presets) != set(BUILTIN_PRESETS.values()):
        raise ValueError("The runtime coefficient file must contain every built-in preset")
    down = [stage(kernels["downsample"])] * LEVELS
    parts = ["// Generated by scripts/bloom_dpf_fit.py."]
    standard = None
    for index, name in BUILTIN_PRESETS.items():
        entry = presets[name]
        fit = {
            "topology": entry.get("topology", "filtered-injection"),
            "recipe_sha256": entry["recipe_sha256"],
            "downsample": [stage(rows) for rows in entry["downsample"]] if "downsample" in entry else down,
            **{kind: [stage(rows) for rows in entry[kind]] for kind in ("upsample", "injection")},
        }
        if "d1_execution" in entry:
            fit["d1_execution"] = entry["d1_execution"]
        if "features" in entry:
            fit["features"] = [
                dict(
                    angle=branch["angle"],
                    short=stage(branch["short"]),
                    long=stage(branch["long"]),
                    **({"level": branch["level"]} if "level" in branch else {}),
                )
                for branch in entry["features"]
            ]
        if index != 0:  # Soft Glow is the unit reference and the empty Custom fallback.
            balance_preset(name, fit, presets["standard"])
        glsl = shader_coefficients(Recipe(name), fit)
        if index == 0:
            standard = glsl
            continue
        directive = "if" if len(parts) == 1 else "elif"
        parts.extend([f"#{directive} SETTING_BLOOM_SHAPE == {index} // {name}, {entry['status']}", glsl])
    # Includes value 0 and settings saved before the menu was condensed.
    parts.extend(["#else // standard", standard, "#endif\n"])
    output.mkdir(parents=True, exist_ok=True)
    (output / "BloomDpfPresets.glsl").write_text("\n".join(parts), encoding="utf-8", newline="\n")
    custom = output / "BloomDpfCustom.glsl"
    if not custom.exists():
        custom.write_text(standard, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate the built-in Bloom DPF shader kernels")
    parser.add_argument("--inputs", type=Path, default=KERNEL_INPUTS)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).resolve().parents[1] / "shaders/techniques/bloom"
    )
    parser.add_argument(
        "--select-fit",
        action="append",
        type=Path,
        default=[],
        help="Explicitly select a new fitted coefficient table for one preset",
    )
    args = parser.parse_args()
    kernels = json.loads(args.inputs.read_text(encoding="utf-8"))
    for path in args.select_fit:
        select_kernel_fit(kernels, json.loads(path.read_text(encoding="utf-8")))
    write_shader_kernels(args.output, kernels)
    if args.select_fit:
        write_kernel_inputs(args.inputs, kernels)
