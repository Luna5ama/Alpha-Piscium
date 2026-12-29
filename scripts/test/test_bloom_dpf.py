"""Regression checks for DPF kernel fitting, sampler geometry and generated shader bindings."""

import json
import math
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy import sparse

SCRIPTS = Path(__file__).resolve().parents[1]
SHADERS = SCRIPTS.parent / "shaders"
sys.path.insert(0, str(SCRIPTS))

import bloom_dpf_geometry as solver
from bloom_dpf_fit import HELD_PHASES, KERNEL_INPUTS, balance_preset, normalize_preset, relative_l2, write_shader_kernels
from bloom_dpf_model import LEVELS
from bloom_dpf_policy import fit_spatial_recipe, training_phases
from bloom_dpf_repack import pack_stage
from bloom_dpf_target import (
    BUILTIN_PRESETS,
    PRESET_NAMES,
    RasterTarget,
    Recipe,
    target_kernel,
)


class KernelTests(unittest.TestCase):
    def test_shift_and_spacing_conserve_each_channel(self):
        image = np.zeros((3, 5, 7), np.float32)
        image[:, 2, 3] = [1, 2, 3]
        kernel = RasterTarget(image, origin=(2.5, 2), pixel_size=2)
        image.fill(0)
        rgb = target_kernel(kernel, 12)
        np.testing.assert_allclose(rgb.sum(axis=(1, 2)), [1, 2, 3])
        np.testing.assert_allclose((rgb * np.arange(-12, 13)).sum(axis=(1, 2)), [1, 2, 3])
        np.testing.assert_allclose((rgb * np.arange(-12, 13)[:, None]).sum(axis=(1, 2)), 0, atol=1.0e-7)
        self.assertFalse(kernel.pixels.flags.writeable)
        self.assertNotEqual(kernel.digest(), RasterTarget(kernel.pixels).digest())

    def test_even_rectangular_canvas_preserves_optical_center(self):
        data = np.zeros((3, 6, 10))
        data[:, 2, 5] = [1.0, 0.8, 0.75]
        target = RasterTarget(data)
        self.assertEqual(target.origin, (4.5, 2.5))
        image = target_kernel(target, 6)
        expected = np.zeros((3, 13, 13))
        expected[:, 5:7, 6:8] = data[:, 2, 5, None, None] * 0.25
        np.testing.assert_allclose(image, expected)
        padded = np.pad(data, ((0, 0), (0, 1), (1, 0)))
        shifted = RasterTarget(padded, origin=(5.5, 2.5))
        np.testing.assert_array_equal(target_kernel(shifted, 6), image)

    def test_bad_raster_or_empty_kernel_is_rejected(self):
        for shape in [(3, 0, 7), (3, 6, 0), (4, 5, 5), (5, 5, 3)]:
            with self.assertRaises(ValueError):
                RasterTarget(np.ones(shape))
        with self.assertRaises(ValueError):
            RasterTarget(np.zeros((3, 5, 5)))
        for value in [-1, np.inf, np.nan]:
            image = np.ones((3, 9, 9))
            image[1] = value
            with self.assertRaises(ValueError):
                RasterTarget(image)
        for args in [{"origin": (np.nan, 0)}, {"pixel_size": 0}, {"origin": (0,)}]:
            with self.assertRaises(ValueError):
                RasterTarget(np.ones((3, 9, 9)), **args)

    def test_absent_channels_stay_zero_in_direct_and_factored_fits(self):
        y, x = np.mgrid[-42:43, -42:43]
        for sigma, factored in [(3.0, False), (16.0, True)]:
            line = np.exp(-0.5 * ((x / sigma) ** 2 + (y / 1.5) ** 2))
            rgb = np.zeros((3, *line.shape), dtype=np.float32)
            rgb[1] = line / line.sum()
            target = RasterTarget(rgb)
            fit, preview = fit_spatial_recipe(target, radius=40, outer_radius=96)
            self.assertEqual(bool(fit["features"]), factored)
            self.assertTrue(np.isfinite(preview["fine"]).all())
            for name in ("fine", "pooled"):
                self.assertFalse(preview[name][:, [0, 2]].any())
                self.assertGreater(preview[name][:, 1].max(), 0)
            for stage in fit["injection"] + [s["long"] for s in fit["features"]]:
                self.assertFalse(np.asarray(stage["rgb_weights"])[:, [0, 2]].any())
            json.dumps(fit, allow_nan=False)

    def test_line_angle_is_inferred_without_recipe(self):
        y, x = np.mgrid[-89:90, -89:90]
        for angle in (13.25, 66.5, 112.75, 179.5):
            t = math.radians(angle)
            ridge = np.exp(-(((x * np.sin(t) - y * np.cos(t)) / 0.9) ** 2))
            rgb = np.stack((ridge, ridge * 0.1, ridge * 0.3))
            rays, width = solver.classify(rgb, 84)
            self.assertEqual(len(rays), 1)
            self.assertLessEqual(abs(rays[0][0] - angle), 0.5)
            self.assertTrue(all(0.25 <= v <= 0.38 for v in width))
        self.assertFalse(solver.classify(np.ones((3, 179, 179)), 84)[0])

    def test_off_axis_strokes_outweigh_accidental_lines(self):
        y, x = np.mgrid[-89:90, -89:90]
        stripe = np.exp(-(y**2))
        # A long intuitively visible line accounts for a minority of this line drawing.
        drawing = stripe + 2 * ((abs(x) > 12) & (abs(y) > 12) & (abs(y) % 7 < 2))
        rgb = np.stack([drawing] * 3)
        self.assertTrue(solver.directions(rgb, 84))
        self.assertFalse(solver.classify(rgb, 84)[0])

    def test_direct_budget_uses_weighted_support(self):
        compact = np.ones((150, 3))
        sparse = np.vstack([compact, np.full((2000, 3), 1.0e-9)])
        self.assertEqual(solver.direct_budget(sparse), solver.DIRECT_BUDGET)
        self.assertEqual(solver.direct_budget(np.empty((0, 3))), solver.DIRECT_BUDGET)
        dense = np.ones((400, 3))
        self.assertGreater(solver.direct_budget(dense), solver.DIRECT_BUDGET)
        self.assertEqual(solver.direct_budget(dense), solver.direct_budget(2 * dense))
        self.assertEqual(solver.direct_budget(np.ones((4000, 3))), solver.DIRECT_BUDGET * 3)

    def test_training_block_excludes_reserved_phase_and_wraps(self):
        first = training_phases(LEVELS, HELD_PHASES)
        self.assertEqual(first, training_phases(LEVELS, HELD_PHASES))
        period = 2**LEVELS
        reserved = [(first[0][0] - period, first[0][1] + period)]
        alternate = training_phases(LEVELS, reserved)
        self.assertTrue(set(first).isdisjoint(alternate))
        self.assertEqual({(x % 2, y % 2) for x, y in alternate}, {(0, 0), (0, 1), (1, 0), (1, 1)})

    def test_preset_ids_and_translations(self):
        lines = (SCRIPTS / "assets/bloom-dpf-presets.tsv").read_text(encoding="utf8").splitlines()
        shapes = [s.split("\t") for s in lines[1:] if not s.startswith("-\t")]
        metadata = {
            key: {"zh": zh, "en": en, "editor_only": number == "-"}
            for number, key, en, zh in (line.split("\t") for line in lines[1:])
        }
        self.assertEqual(PRESET_NAMES, metadata)
        self.assertEqual(
            {key for key, item in metadata.items() if item["editor_only"]},
            {"camera-ten", "cinema-star"},
        )
        ids = [int(row[0]) for row in shapes]
        self.assertEqual(set(ids), set(BUILTIN_PRESETS) | {10})
        header = (SHADERS / "base/Options.glsl").read_text()
        values = re.search(r"#define SETTING_BLOOM_SHAPE 0\s*//\s*\[([^\]]+)\]", header)[1]
        self.assertEqual(list(map(int, values.split())), ids)
        for language, index in (("en_US", 2), ("zh_CN", 3)):
            text = (SHADERS / f"lang/{language}.lang").read_text(encoding="utf8")
            actual = dict(re.findall(r"^value\.SETTING_BLOOM_SHAPE\.(\d+)=(.*)$", text, re.MULTILINE))
            self.assertEqual(actual, {row[0]: row[index] for row in shapes})

    def test_prefilter_reconstruction_mass(self):
        for q in ((0.25, 0.375), (0.27, 0.378), (0.3, 0.3)):
            down, up = solver.kernel(*q)
            self.assertEqual(len(down), LEVELS)
            for stage in (down[0], up[0]):
                self.assertGreaterEqual(stage[:, 2].min(), 0)
                self.assertAlmostEqual(stage[:, 2].sum(), 1.0)
                np.testing.assert_allclose(stage[:, :2].T @ stage[:, 2], 0, atol=1.0e-9)

    def test_factorized_objective_gradient(self):
        # Both terms use non-integer positions. Include one tap near an interpolation knot.
        fine = np.array([[0.012, -0.21]])
        first = np.array([[0.14, -0.13], [0.61, 0.38]])
        second = np.array([[-0.35, 0.43], [0.52, -0.54]])
        far = np.full((LEVELS - 1, 3), 0.04)
        seed = (
            fine,
            np.full((1, 3), 0.19),
            [(17, first, np.full((2, 3), 0.5), second, np.full((2, 3), 0.26))],
            far,
        )
        coords = np.mgrid[-3:4, -3:4].reshape(2, -1).T
        n = len(coords) + len(far)
        systems = [(sparse.eye(n, format="csr"), np.linspace(0.0, 0.1, n), 1.0)] * 3

        def check(fn, u, jac, callback, method, bounds, options):
            loss, actual = fn(u)
            expected = []
            for i in range(len(u)):
                step = np.zeros_like(u)
                step[i] = 1.0e-6
                expected.append((fn(u + step)[0] - fn(u - step)[0]) / 2.0e-6)
            np.testing.assert_allclose(actual, expected, atol=5.0e-7, rtol=1.0e-4)
            return type("Solution", (), {"x": u, "fun": loss})()

        with patch.object(solver, "minimize", side_effect=check):
            levels, features, _ = solver.optimize(
                seed,
                systems,
                coords,
                np.ones(3),
                steps=1,
                cancelled=None,
                progress=None,
            )
        direct = sum(np.sum(s["rgb_weights"], axis=0) for s in levels)
        product = np.prod(
            [np.sum(features[0][key]["rgb_weights"], axis=0) for key in ("short", "long")],
            axis=0,
        )
        np.testing.assert_allclose(direct + product, 1.0, atol=1.0e-9)

    def test_empty_comparison_region_has_no_relative_scale(self):
        residual = np.ones((3, 5))
        self.assertIsNone(relative_l2(residual, np.zeros_like(residual)))
        self.assertIsNone(relative_l2(residual[:, :0], residual[:, :0]))
        self.assertAlmostEqual(relative_l2(residual * 0.1, residual), 0.1)

    def test_small_unlabelled_fit(self):
        y, x = np.mgrid[-48:49, -48:49]
        image = np.exp(-0.5 * ((x - 3.25) ** 2 + (y + 1.5) ** 2) / 2.2**2)
        raw = RasterTarget(np.array([image, image * 2, image * 3]))
        fit, preview = fit_spatial_recipe(raw, radius=32, outer_radius=96)
        self.assertEqual(fit["raster_sha256"], raw.digest())
        self.assertEqual(len(fit["injection"]), LEVELS)
        self.assertFalse(set(fit["training_phases"]) & set(fit["holdout_phases"]))
        self.assertEqual(len(HELD_PHASES), len(preview["fine"]))
        self.assertGreaterEqual(fit["loss"], 0.0)
        self.assertTrue(np.isfinite(preview["fine"]).all())
        self.assertLess(max(t["relative_l2"] for t in fit["holdout"]), 0.15)
        np.testing.assert_allclose(
            np.sum(preview["pooled"], axis=(2, 3)) * preview["pool"] ** 2,
            np.broadcast_to(fit["target_mass_rgb"], (len(HELD_PHASES), 3)),
            rtol=3.0e-5,
        )
        with self.assertRaises(InterruptedError):
            fit_spatial_recipe(raw, cancelled=lambda: True)

    def test_exact_packing_respects_rgb(self):
        old = {
            "offsets": [[0, 0], [1, 0], [0, 1], [1, 1]],
            "rgb_weights": [[k, k * 2, k * 3] for k in (1, 2, 2, 4)],
        }
        packed, proof = pack_stage(old)
        self.assertEqual(len(packed["offsets"]), 1)
        self.assertLess(proof["export_relative_l2"], 8.0e-7)

    def test_normalize_preset_includes_carriers_and_deep_paths(self):
        def stage(value):
            return {"offsets": [[0, 0]], "rgb_weights": [[value] * 3]}

        fit = {key: [stage(1) for _ in range(LEVELS)] for key in ("downsample", "upsample", "injection")}
        fit["features"] = [{"short": stage(2), "long": stage(3), "level": 2}]
        fit["downsample"][1] = stage(2)
        fit["upsample"][2] = stage(3)
        normalize_preset(fit)
        gain = 1 + 2 * (1 + 2 * 3 + 3 * (LEVELS - 2))
        np.testing.assert_allclose(fit["upsample"][0]["rgb_weights"], [[1 / gain] * 3])
        fit["downsample"][0] = stage(0)
        with self.assertRaises(ValueError):
            normalize_preset(fit)

    def test_bloom_balance_preserves_detail_and_limits_tail_to_stars_and_streak(self):
        def stage(value):
            return {"offsets": [[0, 0]], "rgb_weights": [[value] * 3]}

        reference = [[[0, 0, .125, .125, .125]] for _ in range(LEVELS)]
        for name, ev in [("horizontal-streak", -.687), ("camera-six", -.244), ("user-8", -1.062),
                         ("digits-67", -1.182), ("trollface", -.497)]:
            with self.subTest(name=name):
                fit = {key: [stage(1) for _ in range(LEVELS)] for key in ("downsample", "upsample")}
                fit["injection"] = [stage(.2)] * 4 + [stage(.05) for _ in range(4)]
                balance_preset(name, fit, {"injection": reference})
                gain = np.array(fit["upsample"][0]["rgb_weights"])
                np.testing.assert_allclose(gain, 2 ** ev)
                self.assertEqual(fit["injection"][:4], [stage(.2)] * 4)
                for layer in fit["injection"][4:]:
                    if name in ("digits-67", "trollface"):
                        self.assertEqual(layer, stage(.05))
                    else:
                        np.testing.assert_allclose(gain * layer["rgb_weights"], .56 * .125)

    def test_invalid_coefficients_cannot_overwrite_a_shader(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            generated = output / "BloomDpfPresets.glsl"
            generated.write_bytes(b"previous")
            for row in ([], [0, 0, 1, 1], [math.nan, 0, 1, 1, 1], [0, 0, 1, -1, 1], [0, 0, 1, 1, math.inf]):
                selected = json.loads(KERNEL_INPUTS.read_bytes())
                selected["presets"]["user-8"]["features"][0]["short"] = [row]
                with self.subTest(row=row), self.assertRaises(ValueError):
                    write_shader_kernels(output, selected)
                self.assertEqual(generated.read_bytes(), b"previous")
            selected = json.loads(KERNEL_INPUTS.read_bytes())
            del selected["presets"]["standard"]["upsample"][-1]
            with self.assertRaisesRegex(ValueError, "upsample"):
                write_shader_kernels(output, selected)
            self.assertEqual(generated.read_bytes(), b"previous")

    def test_generated_files_and_custom_preservation(self):
        selected = json.loads(KERNEL_INPUTS.read_bytes())
        self.assertEqual(set(selected["presets"]), set(BUILTIN_PRESETS.values()))
        self.assertEqual(set(BUILTIN_PRESETS), {0, 2, 4, 8, 9, 11})
        for key, entry in selected["presets"].items():
            self.assertEqual(entry["recipe_sha256"], Recipe(key).digest())
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            write_shader_kernels(output, selected)
            for name in ("BloomDpfCustom.glsl", "BloomDpfPresets.glsl"):
                self.assertEqual(
                    (output / name).read_bytes(),
                    (SHADERS / "techniques/bloom" / name).read_bytes(),
                )
            self.assertIn("#else // standard", (output / "BloomDpfPresets.glsl").read_text())
            custom = output / "BloomDpfCustom.glsl"
            custom.write_bytes(b"custom")
            write_shader_kernels(output, selected)
            self.assertEqual(custom.read_bytes(), b"custom")

    def test_disjoint_physical_tiles(self):
        bindings = (SHADERS / "base/Textile.glsl").read_text()
        source = (SHADERS / "techniques/Bloom.comp.glsl").read_text()
        helper = (SHADERS / "techniques/Bloom.glsl").read_text()
        names = re.findall(r"(transient_gi\w*)_store\(pos, vec4\(bloom_dpfFeature", source)
        self.assertEqual(len(names), solver.MAX_FACTORS)
        for i, name in enumerate(names):
            self.assertIn(
                f"{name}_store(pos, vec4(bloom_dpfFeature(center, vec4(raw), {i})",
                source,
            )
            self.assertIn(f"{name}_sample(uv)", helper)
        names += ["transient_bloomRaw", "transient_bloomReconstruction"]
        offsets = set()
        for name in names:
            read = re.search(
                rf"#define {name}_sample\(x\).*?_shadesmith_RGBA16F_(\d+)_UV_TO_UV",
                bindings,
            )[1]
            write = re.search(
                rf"#define {name}_store\(x, v\).*?_shadesmith_RGBA16F_(\d+)_TEXEL_TO_TEXEL",
                bindings,
            )[1]
            self.assertEqual(read, write)
            origin = re.search(
                rf"#define _shadesmith_RGBA16F_{read}_OFFSET \(uval_mainImageSizeI \* ivec2\((\d+), (\d+)\)\)",
                bindings,
            ).groups()
            self.assertNotIn(origin, offsets)
            offsets.add(origin)


if __name__ == "__main__":
    unittest.main()
