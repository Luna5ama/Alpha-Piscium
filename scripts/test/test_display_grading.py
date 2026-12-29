"""Regress SDR/HDR grading with the pack's GLSL, lookup tables and setup passes.

From scripts/ run: python -B test/test_display_grading.py
Install numpy and moderngl. On Windows set AP_MESA to a Mesa llvmpipe directory.
Set AP_GRADING_BASE to a local Git revision for bitwise no-edit comparisons.
This checks the shader handoff, not HDR Mod, the compositor or the monitor.
"""

import colorsys
import os
import unittest

import numpy as np

from display_probe import Pack, Renderer, software_gl


PCC = dict(PRIMARY_COLOR_CALIBRATION=True, PCC_RED_HUE=16, PCC_GREEN_SAT=-12, PCC_BLUE_HUE=-7)
HSL = dict(HCM_COLOR_MIXER=True, HCM_RED_HUE=-23, HCM_GREEN_SAT=-42, HCM_ORANGE_LUM=12,
           HCM_BLUE_LUM=-28, HCM_AQUA_HUE=32)
BOTH = {**PCC, **HSL}
BANDS = "RED ORANGE YELLOW GREEN AQUA BLUE MAGENTA PINK".split()
PAPER = 203
PEAK = 1000


def samples():
    rng = np.random.default_rng(12111)
    gray = np.array([0., 1.e-6, .002, .01, .18, .5, 1., 2., 4., 16., 64., 1024., 65504.])
    signed = rng.uniform(-.4, 1.5, (512, 3)) * np.exp2(rng.uniform(-6, 8, (512, 1)))
    positive = rng.uniform(.001, 1., (1024, 3)) * np.exp2(rng.uniform(-4, 6, (1024, 1)))
    return np.vstack([np.repeat(gray[:, None], 3, axis=1), signed, positive,
                      [-65504, 65504, 65504], [0, 0, -65504], [-1, -1, -1], [.23, .23, .230001]]).astype("f4")


def encode(x):
    v = np.abs(x)
    return np.sign(x) * np.where(v > .0031308, 1.055 * v ** (1 / 2.4) - .055, 12.92 * v)


def decode(x):
    v = np.abs(x.astype(float))
    return np.sign(x) * np.where(v > .04045, ((v + .055) / 1.055) ** 2.4, v / 12.92)


def xyz_matrix(*primaries):
    xy = np.array(primaries).reshape(3, 2)
    axes = np.column_stack([xy, 1. - xy.sum(axis=1)]).T
    return axes * np.linalg.solve(axes, np.array([.3127, .329, .3583]) / .329)


BT709 = xyz_matrix(.64, .33, .30, .60, .15, .06)
P3 = xyz_matrix(.68, .32, .265, .69, .15, .06)
BT2020 = xyz_matrix(.708, .292, .17, .797, .131, .046)


def calibration():
    # Independent xy construction for the PCC settings above, using the pack's sRGB primaries.
    xyz = np.array([[.4124, .3576, .1805], [.2126, .7152, .0722], [.0193, .1192, .9505]])
    white = xyz.sum(axis=1)
    center = (white / white.sum())[:2]
    xy = (xyz / xyz.sum(axis=0))[:2].T
    angles = np.radians([4., 0., -1.75])
    scales = [1., .88, 1.]
    for i, a in enumerate(angles):
        turn = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        xy[i] = center + scales[i] * turn @ (xy[i] - center)
    axes = np.column_stack([xy, 1. - xy.sum(axis=1)]).T
    return np.linalg.solve(xyz, axes * np.linalg.solve(axes, white))


def mix_hsl(color):
    h, light, sat = colorsys.rgb_to_hls(*color)
    angles = [0, 30, 60, 120, 180, 240, 300, 330, 360]
    for channel in ("HUE", "SAT", "LUM"):
        values = [HSL.get(f"HCM_{band}_{channel}", 0) for band in BANDS]
        edit = np.interp(h * 360., angles, values + values[:1]) / 100.
        if channel == "HUE":
            shift = edit / 6.
        elif channel == "SAT":
            sat = np.clip(sat * (1. + edit), 0., 1.)
        else:
            light = np.clip(light + 2. * edit * light * (1. - light), 0., 1.)
    return colorsys.hls_to_rgb((h + shift) % 1., light, sat)


def grade(rgb, hdr):
    linear = rgb @ calibration().T
    if not hdr:
        linear = np.clip(linear, 0., 1.)
    low = np.minimum(0., linear.min(axis=1, keepdims=True))
    width = np.maximum(1., linear.max(axis=1, keepdims=True)) - low
    unit = encode((linear - low) / width)
    mixed = np.array([mix_hsl(c) for c in unit])
    return low + width * decode(mixed) if hdr else mixed


def look(encoded, preset, hdr):
    if preset == 0:
        return encoded
    gain, power, sat = {1: ([1., .9, .5], .8, .8), 2: (1., 1.35, 1.4), 3: (1., 1.1, 1.3)}[preset]
    base = encoded * gain
    x = np.sign(base) * np.abs(base) ** power if hdr else np.maximum(base, 0.) ** power
    y = x @ np.array([.2126, .7152, .0722])
    return y[:, None] + sat * (x - y[:, None])


class DisplayGrading(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.name == "nt" and "AP_MESA" not in os.environ:
            raise unittest.SkipTest("Set AP_MESA to the Mesa directory containing opengl32.dll")
        ctx = software_gl()
        cls.addClassCleanup(ctx.release)
        cls.renderer = Renderer(Pack(), ctx)
        cls.addClassCleanup(cls.renderer.close)
        cls.rgb = samples()

    def results(self, options, peak=0, rgb=None, **kwargs):
        out = self.renderer.render(self.rgb if rgb is None else rgb, options, peak=peak, **kwargs)
        self.assertTrue(np.isfinite(out).all(), options)
        return out

    def assertSame(self, a, b):
        np.testing.assert_array_equal(a.view("u4"), b.view("u4"))

    def assertMoved(self, a, b):
        self.assertGreater(np.max(np.abs(a - b)), 1.e-4)

    def test_skibidi_0081_boundary(self):
        # SVR-026, reviewed S4 at 0 EV. AP0 from 0081 (top-left coordinates):
        # (4085,1055), the wall across x=4012..4020 at y=1404, then the actual
        # sphere/ground edge at x=3844 and y=1512..1513. Keep that last step.
        ap0 = np.array([
            [0.37353515625, 0.036529541015625, 1.5966796875],
            [1.4619140625, 0.57958984375, 5.234375],
            [1.455078125, 0.55712890625, 5.25390625],
            [1.46484375, 0.52880859375, 5.359375],
            [1.435546875, 0.50048828125, 5.296875],
            [1.404296875, 0.4755859375, 5.21875],
            [1.4013671875, 0.447998046875, 5.26953125],
            [1.3671875, 0.426513671875, 5.16796875],
            [1.3408203125, 0.403564453125, 5.1015625],
            [1.3623046875, 0.38623046875, 5.2421875],
            [0.2467041015625, 0.0198516845703125, 1.0458984375],
            [0.87890625, 0.027740478515625, 3.884765625],
        ], dtype="f4")
        neutral = [
            [104, 89, 244], [180, 188, 255], [179, 187, 255], [180, 187, 255], [179, 185, 255], [178, 184, 255],
            [178, 184, 255], [177, 182, 255], [176, 181, 255], [177, 182, 255], [82, 59, 228], [156, 153, 255],
        ]
        custom = [
            [95, 84, 253], [176, 181, 255], [175, 180, 255], [176, 180, 255], [174, 178, 255], [173, 177, 255],
            [173, 177, 255], [172, 175, 255], [171, 174, 255], [172, 175, 255], [78, 68, 245], [148, 145, 255],
        ]
        # Allow one code of variation from floating-point shader compilation.
        # The old purple wall deviated by up to 27 codes on this short line.
        for look, expected in [(0, neutral), (3, custom)]:
            with self.subTest(look=look):
                settings = dict(DRT_TYPE=0, WORKING_COLOR_SPACE=6, TONE_MAPPING_LOOK=look,
                                OUTPUT_COLOR_SPACE=1, OUTPUT_TRANSFER_FUNC=3)
                rgb = self.results(settings, rgb=ap0, stage="displayGraded")
                np.testing.assert_allclose(np.rint(rgb * 255.), expected, atol=1, rtol=0)

    def test_each_control(self):
        for drt in range(4):
            for peak in [0, PEAK]:
                def render(**options):
                    return self.results(dict(DRT_TYPE=drt, **options), peak)

                base = render()
                self.assertSame(base, render(PCC_RED_SAT=70, HCM_BLUE_LUM=40, COLOR_GRADING_COLOR_SPACE=3,
                                             COLOR_GRADING_TRANSFER_FUNC=6))
                self.assertSame(base, render(PRIMARY_COLOR_CALIBRATION=True, HCM_COLOR_MIXER=True,
                                             COLOR_GRADING_COLOR_SPACE=6, COLOR_GRADING_TRANSFER_FUNC=7))
                for prefix, toggle, bands, operations in [
                    ("PCC", "PRIMARY_COLOR_CALIBRATION", ["RED", "GREEN", "BLUE"], ["HUE", "SAT"]),
                    ("HCM", "HCM_COLOR_MIXER", BANDS, ["HUE", "SAT", "LUM"]),
                ]:
                    for band in bands:
                        for op in operations:
                            key = f"{prefix}_{band}_{op}"
                            with self.subTest(drt=drt, peak=peak, slider=key):
                                self.assertMoved(base, render(**{toggle: True, key: 47 if op == "HUE" else -41}))
                both = render(**BOTH)
                for key, choices in [("COLOR_GRADING_TRANSFER_FUNC", range(8)),
                                     ("COLOR_GRADING_COLOR_SPACE", range(1, 9))]:
                    for i in choices:
                        with self.subTest(drt=drt, peak=peak, option=key, value=i):
                            value = render(**BOTH, **{key: i})
                            same = i == 3 if key.endswith("FUNC") else i in (1, 2)
                            (self.assertSame if same else self.assertMoved)(both, value)
                self.assertSame(render(**PCC), render(**PCC, COLOR_GRADING_TRANSFER_FUNC=6))
                output = render(**BOTH, OUTPUT_TRANSFER_FUNC=0, OUTPUT_COLOR_SPACE=4)
                (self.assertSame if peak else self.assertMoved)(both, output)
                if drt == 1:
                    self.assertSame(both, self.results(dict(**BOTH, DRT_TYPE=4), peak))

    def test_order_and_look(self):
        # Check an independent prediction where the final gamut limit is inactive.
        # Keep saturated primaries, negative values and clipping for a separate bounds test.
        rgb = self.rgb[525:653]
        for drt in range(4):
            for peak in [0, PEAK]:
                reference = None
                for preset in range(4):
                    with self.subTest(drt=drt, peak=peak, look=preset):
                        opt = dict(**BOTH, DRT_TYPE=drt, TONE_MAPPING_LOOK=preset, TARGET_GAMUT=0)
                        base = self.results(opt, peak, rgb, stage="displayLinear")
                        if reference is None:
                            reference = base
                        elif drt == 0:
                            self.assertMoved(reference, base)
                        else:
                            self.assertSame(reference, base)
                        intermediate = base @ calibration().T
                        valid = np.ptp(np.clip(intermediate, 0., 1.), axis=1) > .01
                        expected = grade(base, peak)
                        if drt != 0:
                            code = encode(expected) if peak else expected
                            result = look(code, preset, peak)
                            expected = decode(result) if peak else np.clip(result, 0., 1.)
                        if peak:
                            valid &= (expected > .001).all(axis=1) & (expected < peak / PAPER - .001).all(axis=1)
                            expected = encode(expected)
                        self.assertGreater(valid.sum(), 10)
                        actual = self.results(opt, peak, rgb)
                        np.testing.assert_allclose(actual[valid], expected[valid], atol=6.e-5, rtol=2.e-5)

    def test_signed_and_above_paper(self):
        # Direct linear grading inputs isolate the edit from the DRT and final gamut limit.
        rgb = np.array([[.75, .3, .15], [.15, .6, .73], [.25, .19, .38], [1.8, .55, .27],
                        [-.16, 1.1, .25], [.13, .22, 3.8], [.9, -.1, 1.4]], dtype="f4")
        hdr = self.results(BOTH, PEAK, rgb, stage="displayGrade")
        sdr = self.results(BOTH, 0, rgb, stage="displayGrade")
        np.testing.assert_allclose(hdr, grade(rgb, True), atol=1.e-5)
        np.testing.assert_allclose(sdr, grade(rgb, False), atol=1.e-5)
        np.testing.assert_allclose(decode(sdr[:3]), hdr[:3], atol=1.e-5)
        self.assertGreater(hdr.max(), 1.5)
        self.assertLess(hdr.min(), -.01)
        for i in range(8):
            opt = dict(**BOTH, COLOR_GRADING_TRANSFER_FUNC=i)
            a = self.results(opt, PEAK, rgb[:3], stage="displayGrade")
            b = self.results(opt, 0, rgb[:3], stage="displayGrade")
            valid = ((a > .001) & (a < .999)).all(axis=1)
            self.assertTrue(valid.any(), i)
            np.testing.assert_allclose(decode(b[valid]), a[valid], atol=1.e-5)

    def test_near_gray_lightness(self):
        # The rounded colors are nearly neutral even when HSL assigns a blue hue.
        rgb = np.array([[.23, .23, .230001], [.99966, .99958, .99982]], dtype="f4")
        for tf in [0, 3, 6, 7]:
            opt = dict(HCM_COLOR_MIXER=True, HCM_BLUE_LUM=-41, COLOR_GRADING_TRANSFER_FUNC=tf)
            hdr = self.results(opt, PEAK, rgb, stage="displayGrade")
            self.assertSame(hdr, rgb)
            sdr = self.results(opt, 0, rgb, stage="displayGrade")
            np.testing.assert_allclose(decode(sdr), rgb, atol=1.e-6)

    def test_neutrals_and_collapsed_primaries(self):
        gray = np.geomspace(1.e-6, 4.9, 257).astype("f4")[:, None] * np.ones(3, dtype="f4")
        lum = {f"HCM_{band}_LUM": (-1) ** i * 60 for i, band in enumerate(BANDS)}
        for i in range(1, 9):
            opt = dict(**PCC, HCM_COLOR_MIXER=True, **lum, COLOR_GRADING_COLOR_SPACE=i)
            out = self.results(opt, PEAK, gray, stage="displayGrade")
            np.testing.assert_allclose(out, gray, rtol=2.e-5, atol=2.e-6)
        rgb = np.array([[.2, .5, .9], [.18, .18, .18], [1., .3, .01]], dtype="f4")
        y = rgb @ np.array([.2126, .7152, .0722])
        for mask in (3, 5, 6, 7):
            sat = {f"PCC_{c}_SAT": -100 for i, c in enumerate(("RED", "GREEN", "BLUE")) if mask & (1 << i)}
            opt = dict(PRIMARY_COLOR_CALIBRATION=True, **sat)
            for peak in (0, PEAK):
                out = self.results(opt, peak, rgb, stage="displayGrade")
                expected = y if peak else encode(y)
                np.testing.assert_allclose(out, np.tile(expected[:, None], (1, 3)), atol=2.e-6)

    def test_target_and_white_levels(self):
        for drt in range(4):
            for target, matrix in enumerate([BT709, P3, BT2020, P3]):
                opt = dict(**BOTH, DRT_TYPE=drt, TARGET_GAMUT=target)
                self.assertSame(self.results(opt), self.results(dict(opt, TARGET_GAMUT=0)))
                for paper, peak, ui in [(280, 500, 280), (203, 1000, 400), (500, 500, 120)]:
                    with self.subTest(drt=drt, target=target, paper=paper, ui=ui):
                        out = self.results(opt, peak, paper=paper, ui=ui)
                        linear = self.results(opt, peak, paper=paper, stage="displayGraded")
                        actual = decode(out) * (ui / paper)
                        np.testing.assert_allclose(actual, linear, atol=1.e-5)
                        for gamut in (matrix, BT2020):
                            color = actual @ BT709.T @ np.linalg.inv(gamut.T)
                            self.assertGreaterEqual(color.min(), -1.e-5)
                            self.assertLessEqual(color.max(), peak / paper + 1.e-5)
                        if target == 2 and peak > paper:
                            self.assertLess(actual.min(), -.001)

    @unittest.skipUnless(os.environ.get("AP_GRADING_BASE"), "Optional comparison against AP_GRADING_BASE")
    def test_no_edit_against_git(self):
        old = Renderer(Pack(os.environ["AP_GRADING_BASE"]), self.renderer.ctx)
        self.addCleanup(old.close)
        for drt in range(4):
            for peak in [0, PEAK]:
                looks = [dict(TONE_MAPPING_LOOK=preset) for preset in range(4)]
                looks += [dict(TARGET_GAMUT=0, TONE_MAPPING_LOOK=0), dict(TARGET_GAMUT=2),
                          dict(TONE_MAPPING_SLOPE_R=.85, TONE_MAPPING_OFFSET_B=-.15,
                               TONE_MAPPING_POWER_G=1.52, TONE_MAPPING_SATURATION=.87)]
                for cfg in looks:
                    with self.subTest(drt=drt, peak=peak, settings=cfg):
                        opt = dict(DRT_TYPE=drt, **cfg)
                        self.assertSame(self.results(opt, peak), old.render(self.rgb, opt, peak))


if __name__ == "__main__":
    unittest.main(verbosity=2)
