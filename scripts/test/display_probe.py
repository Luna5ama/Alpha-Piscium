"""Run the pack's display transforms on float32 samples with Mesa llvmpipe.

Requires numpy and moderngl. Windows also needs AP_MESA set to the directory
containing Mesa's opengl32.dll. No running game or display profile is used.
"""

import os
from pathlib import Path
import re
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

DRT = "techniques/displaytransform/DRT.glsl"
MAIN = """
layout(local_size_x = 64) in;
layout(std430, binding=0) readonly buffer Samples { vec4 scene[]; };
layout(std430, binding=1) writeonly buffer Result { vec4 result[]; };
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= scene.length()) return;
    vec4 c = scene[i];
    _displaytransform_DRT_apply(c);
    result[i] = c;
}
"""


def software_gl():
    os.environ.update(LIBGL_ALWAYS_SOFTWARE="1", GALLIUM_DRIVER="llvmpipe", LP_NUM_THREADS="1",
                      MESA_GL_VERSION_OVERRIDE="4.6", MESA_GLSL_VERSION_OVERRIDE="460")
    if os.name == "nt":
        import ctypes
        path = Path(os.environ["AP_MESA"]).resolve(strict=True)
        with os.add_dll_directory(str(path)):
            ctypes.WinDLL(str(path / "opengl32.dll"))
    import moderngl
    ctx = moderngl.create_standalone_context(require=460, **({} if os.name == "nt" else {"backend": "egl"}))
    if "llvmpipe" not in ctx.info["GL_RENDERER"]:
        raise RuntimeError("Expected software OpenGL, got " + ctx.info["GL_RENDERER"])
    return ctx


class Pack:
    def __init__(self, revision=None):
        self.revision = revision
        self.files = {}
        options = self.read("base/Options.glsl")
        self.defaults = dict(re.findall(r"^#define SETTING_(\w+) ([\d.-]+)", options, re.M))
        self.flags = set(re.findall(r"^(?://)?#define SETTING_(\w+)$", options, re.M))
        self.enabled = set(re.findall(r"^#define SETTING_(PRIMARY_COLOR_CALIBRATION|HCM_COLOR_MIXER)$", options, re.M))
        self.preamble = self.library()
        self.dispatch = self.expand(DRT)

    def binary(self, name):
        if name not in self.files:
            if self.revision is None:
                self.files[name] = (ROOT / "shaders" / name).read_bytes()
            else:
                self.files[name] = subprocess.check_output(
                    ["git", "show", f"{self.revision}:shaders/{name}"], cwd=ROOT
                )
        return self.files[name]

    def read(self, name):
        return self.binary(name).decode("utf-8-sig").replace("\r\n", "\n") + "\n"

    def library(self):
        # Use the generated conversions and atlas addressing, without the terrain and camera dependencies in Base.
        math = self.read("util/Math.glsl")
        colors = self.read("util/Colors.glsl")
        textile = self.read("base/Textile.glsl")
        macros = ("#define PI ", "#define PI_2 ", "#define saturate(")
        defs = [line for line in math.splitlines() if line.startswith(macros)]
        defs += [line for line in colors.splitlines() if line.startswith("#define COLORS_")]
        defs += [self.read("util/colors/ColorSpaces.glsl"),
                 self.read("util/colors/TransferFunctions.glsl").replace('#include "/util/Math.glsl"', "")]
        for fn in ("ivec2 _textile_texelToTexel(", "vec2 _textile_uvToUV("):
            start = textile.index(fn)
            defs.append(textile[start:textile.index("\n}", start) + 2])
        defs += [line for line in textile.splitlines() if line.startswith(
            ("#define _shadesmith_FR32F_", "#define persistent_skibidi")
        )]
        return "\n".join(defs) + "\n"

    def expand(self, name):
        def include(match):
            target = match[1]
            if target == "/util/Colors.glsl":
                return ""
            path = target[1:] if target.startswith("/") else (Path(name).parent / target).as_posix()
            return self.expand(path)
        return re.sub(r'^#include "([^"]+)"', include, self.read(name), flags=re.M)

    def defines(self, options, hdr):
        defs = {k: v for k, v in self.defaults.items() if k.startswith(
            ("DRT_", "TARGET_", "TONE_MAPPING_", "PCC_", "HCM_", "COLOR_GRADING_", "OUTPUT_", "WORKING_"))}
        defs.update(dict.fromkeys(self.enabled, ""))
        for k, v in options.items():
            if k not in defs and k not in self.flags:
                raise ValueError("Unknown option " + k)
            if v is False:
                defs.pop(k, None)
            else:
                defs[k] = "" if v is True else v
        header = "#version 460\n"
        if hdr:
            header += "#define HDR_MOD_INSTALLED\n#define HDR_ENABLED\n"
        return header + "".join(f"#define SETTING_{k} {v}\n" for k, v in defs.items()) + self.preamble


class Renderer:
    def __init__(self, pack, ctx):
        self.pack, self.ctx = pack, ctx
        self.textures = {}
        self.atlases = {}
        self.setup_sources = [pack.expand(f"pass/setup/Skibidi{stage}.comp.glsl") for stage in ("Shell", "Envelope")]
        # The setup and display programs share declarations. Derive the union so
        # comparisons against older packs check the bindings of their own revision.
        expected = set(re.findall(r"^uniform sampler[23]D (usam_skibidi\w+);",
                                  "\n".join([pack.dispatch, *self.setup_sources]), re.M))
        for line in pack.read("shaders.properties").splitlines():
            if not line.startswith("customTexture.usam_skibidi"):
                continue
            key, declaration = line.split("=")
            name = key.split(".")[1]
            if name in self.textures:
                raise ValueError("Duplicate Skibidi texture " + name)
            path, kind, fmt, *dims, channels, scalar = declaration.split()
            size = tuple(map(int, dims))
            raw = pack.binary(path)
            if kind == "TEXTURE_3D":
                # The pack uploads RGB16 UNORM. Expand the same words to normalized floats for ModernGL.
                if (fmt, channels, scalar) != ("RGB16", "RGB", "UNSIGNED_SHORT"):
                    raise ValueError(declaration)
                normalized = np.frombuffer(raw, "<u2").astype("f4") * np.float32(1 / 65535)
                tex = ctx.texture3d(size, 3, normalized, dtype="f4")
            else:
                if kind != "TEXTURE_2D" or scalar != "FLOAT" or fmt != channels + "32F":
                    raise ValueError(declaration)
                tex = ctx.texture(size, len(channels), raw, dtype="f4")
            self.textures[name] = self.filtered(tex)
        mismatch = expected ^ self.textures.keys()
        if mismatch:
            raise ValueError(f"Skibidi samplers disagree with shaders.properties: {sorted(mismatch)}")

    @staticmethod
    def filtered(tex):
        tex.repeat_x = tex.repeat_y = False
        if hasattr(tex, "repeat_z"):
            tex.repeat_z = False
        return tex

    def bind(self, program, atlas=None):
        for i, (name, tex) in enumerate(self.textures.items()):
            if name in program:
                program[name] = i
                tex.use(i)
        if atlas is not None and "usam_fr32f" in program:
            program["usam_fr32f"] = len(self.textures)
            atlas.use(len(self.textures))

    def setup(self, options):
        # The two setup programs build the same BT.709 anchor for every HDR peak and target.
        look = {k: v for k, v in options.items() if k.startswith("TONE_MAPPING_")}
        key = tuple(sorted(look.items()))
        if key not in self.atlases:
            size = re.search(r"_shadesmith_FR32F_ATLAS_SIZE_I ivec2\((\d+), (\d+)\)", self.pack.preamble)
            atlas = self.filtered(self.ctx.texture(tuple(map(int, size.groups())), 1, dtype="f4"))
            atlas.bind_to_image(0, read=False, write=True)
            for code in self.setup_sources:
                groups = re.search(r"const ivec3 workGroups = ivec3\((\d+), (\d+), (\d+)\)", code)
                prog = self.ctx.compute_shader(self.pack.defines(look, False) + code)
                self.bind(prog)
                prog.run(*map(int, groups.groups()))
                self.ctx.memory_barrier()
                prog.release()
            self.atlases[key] = atlas
        return self.atlases[key]

    def render(self, rgb, options, peak=0, paper=203., ui=None, stage=None):
        ctx = self.ctx
        src = self.pack.defines(options, peak > 0) + "uniform sampler2D usam_fr32f;\n"
        main = MAIN if stage is None else MAIN.replace("_displaytransform_DRT_apply(c);", f"c.rgb = {stage}(c.rgb);")
        src += self.pack.dispatch + main
        atlas = self.setup(options) if int(options.get("DRT_TYPE", self.pack.defaults["DRT_TYPE"])) == 0 else None
        program = ctx.compute_shader(src)
        self.bind(program, atlas)
        for name, value in (("HdrGamePeakBrightness", peak), ("HdrGamePaperWhiteBrightness", paper),
                            ("HdrUIBrightness", paper if ui is None else ui)):
            if name in program:
                program[name] = float(value)
        samples = np.ones((rgb.size // 3, 4), dtype="f4")
        samples[:, :3] = rgb.reshape(-1, 3)
        source, dest = ctx.buffer(samples), ctx.buffer(reserve=samples.nbytes)
        source.bind_to_storage_buffer(0)
        dest.bind_to_storage_buffer(1)
        program.run((len(samples) + 63) // 64)
        ctx.memory_barrier()
        data = np.frombuffer(dest.read(), dtype="f4").reshape(-1, 4)
        source.release()
        dest.release()
        program.release()
        if not np.all(data[:, 3] == 1.0):
            raise AssertionError("Missing samples or changed alpha")
        return np.ascontiguousarray(data[:, :3]).reshape(rgb.shape)

    def close(self):
        for tex in (*self.atlases.values(), *self.textures.values()):
            tex.release()
