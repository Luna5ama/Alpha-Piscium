"""Bake the immutable part of AP's 100-nit v44 formation from the accepted bench.

Run inside a functional GPU scope, with --bench pointing at a clean checkout
of 340f7111e02fcaf0f3fd50fb92d191d76b903805. The game computes Look and
target-specific bounds when the pack loads.
"""
import argparse
from pathlib import Path
import subprocess
import sys
import hashlib
import numpy as np

REVISION = "340f7111e02fcaf0f3fd50fb92d191d76b903805"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--bench", type=Path, required=True)
parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "shaders/textures")
args = parser.parse_args()
if subprocess.check_output(["git", "-C", args.bench, "rev-parse", "HEAD"], text=True).strip() != REVISION:
    parser.error("The calibrated v43 anchor requires bench revision " + REVISION)
if subprocess.run(["git", "-C", args.bench, "diff", "--quiet", "HEAD", "--", "shaders/ap", "tools"]).returncode:
    parser.error("The reference shader or tools have local changes")
sys.path.insert(0, str(args.bench.resolve() / "tools"))
from drt_probe import Probe, low_priority
from skibidi_axis_chart import edge_radii, xyz_at_radius
from skibidi_radial_spacing import AP0_TO_REC2020, RadialSpacing, V44_CALIBRATION, V44_SHA256
from skibidi_ucs_paths import DisplayGamut
from skibidi_v41_geometry import XYZ_TO_REC2020

low_priority()
args.out.mkdir(parents=True, exist_ok=True)
if hashlib.sha256(V44_CALIBRATION.read_bytes()).hexdigest() != V44_SHA256:
    parser.error("Unexpected calibration digest")
gamut = DisplayGamut()
model = RadialSpacing(gamut, V44_CALIBRATION)
knots = np.arange(len(model.hues) + 1)[:, None] % len(model.hues)
axis = np.linspace(0., 1., 1025)[None, :]
curves = []
for look in ("neutral", "custom"):
    rank, envelope = model.profiles[look]
    for coeff, grid in ((rank, model.r), (envelope, model.t)):
        curves.append(model.interpolate(coeff, grid, axis, knots, knots, 0.))
np.stack(curves, axis=-1).astype("<f4").tofile(args.out / "skibidi-v44-curves.bin")
gamut.gray_ab(axis.ravel() * gamut.jwhite).astype("<f4").tofile(args.out / "skibidi-v44-gray.bin")

x = np.linspace(0., 1., 8193)
m1, m2 = 2610 / 16384, 1.7 * 2523 / 32
c1, c2, c3 = 3424 / 4096, 2413 / 128, 2392 / 128
p = (2 * x*x * .01) ** m1
encode = ((c1 + c2*p) / (1 + c3*p)) ** m2
p = (.65*x) ** (1 / m2)
decode = 100 * (np.maximum(p-c1, 0.) / (c2-c3*p)) ** (1 / m1)
np.stack([encode, decode], axis=-1).astype("<f4").tofile(args.out / "skibidi-v44-cones.bin")

def write_slice(stream, pixels):
    # Iris uploads these RGB16 textures with four-byte unpack alignment.
    padded = np.concatenate([pixels, pixels[:, -1:]], axis=1)
    np.rint(padded.clip(0, 1) * 65535).astype("<u2").tofile(stream)

probe = Probe(args.bench / "shaders/ap", defines={"SETTING_AGX_LOOK": 0, "SKIBIDI_V43_SDR": 1})
try:
    hue = np.arange(193) / 192
    angle = np.pi/4 * (1 - 3*np.arange(97)[:, None] / 96)
    lo, hi = np.sin(angle), np.cos(angle)
    corners = np.clip(np.abs((hue[:, None] + [0., 2/3, 1/3]) % 1 * 6 - 3) - 1, 0, 1)
    direction = (lo[..., None] + (hi-lo)[..., None]*corners) / np.maximum(abs(hi), abs(lo))[..., None]
    to_ap0 = np.linalg.inv(AP0_TO_REC2020).T
    with (args.out / "skibidi-v43-anchor.bin").open("wb") as stream:
        for ev in np.linspace(-24., 16., 161):
            ray = direction @ to_ap0 * np.exp2(ev)
            write_slice(stream, np.concatenate([probe.render(ray[:64]), probe.render(ray[64:])]))
    radius = edge_radii(model.hues, XYZ_TO_REC2020) * np.arange(1, 26) / 25
    rgb = xyz_at_radius(model.hues, radius) @ XYZ_TO_REC2020.T
    rgb /= rgb.max(axis=-1, keepdims=True)
    exposure = np.exp2(np.linspace(-24., 16., 321))[None, :, None]
    with (args.out / "skibidi-v43-family.bin").open("wb") as stream:
        for family in rgb:
            write_slice(stream, probe.render((family @ to_ap0)[:, None, :] * exposure))
    # Local anchor around the Rec.2020 blue cusp. Keep these bounds in
    # sync with skAnchor in SkibidiV44.glsl.
    blue_hue = np.linspace(.651, .699, 81)[:, None]
    blue_angle = np.pi/4 * (1 - 3*np.linspace(.292, .384, 81)[:, None])
    blue_lo, blue_hi = np.sin(blue_angle), np.cos(blue_angle)
    blue_corners = np.clip(np.abs((blue_hue + [0., 2/3, 1/3]) % 1 * 6 - 3) - 1, 0, 1)
    blue_direction = ((blue_lo[..., None] + (blue_hi-blue_lo)[..., None]*blue_corners)
                      / np.maximum(abs(blue_lo), abs(blue_hi))[..., None])
    blue_ap0 = blue_direction @ to_ap0
    with (args.out / "skibidi-v43-blue-anchor.bin").open("wb") as stream:
        for ev in np.linspace(-5., 3., 65):
            ray = blue_ap0 * np.exp2(ev)
            write_slice(stream, np.concatenate([probe.render(ray[:64]), probe.render(ray[64:])]))
finally:
    probe.close()
