# Alpha Piscium Roadmap
December 2026

## 1.10 · Parallax Mapping & Color Grading
Released with steep and smooth parallax mapping, parallax shadows and GI, and new grading controls.
**1.10.x** Fix parallax mapping for packs that mix texture resolutions. Bring the fix to 2.x too.

## 2.0 · World-Space GI
Preparing for beta. Combine screen-space and voxel tracing, support cutouts and biome tinting, and restore Iris 1.10.4 support.
**2.0.x** Improve performance, VRAM use and compatibility.

## 2.1 · Image Formation & HDR
Rework auto exposure and add DPF Bloom, creative Looks and HDR Mod support. Skibidi DRT becomes the default, with AgX, OpenDRT and Psychov30 as alternatives. Keep 2.0 TAA.

## 2.2 · Translucency & Lighting
Trace reflections and refractions through water and glass. Add world lighting for hands and held items, improve leaf scattering and revisit photon tracing for underwater caustics.

## 2.3 · Atmosphere, Clouds & Volumetrics
Unify all ten cloud genera, atmospheric scattering, fog and local lighting. Bring cloud shadows to terrain and volumetrics, and account for sky, clouds and fog in GI, reflections and refractions. Improve light shafts, frame times, shader compilation and clarity in motion.

## 2.4 · GI Quality & Denoising
Improve ReSTIR GI sampling, reuse and response to changing lights. Let held lights illuminate the world. Reduce noise in motion and preserve highlights even with TAA off.

## 2.5 · Temporal Reconstruction
Unify native TAA and upscaling in our own algorithm. Reduce shimmer and ghosting, sharpen moving foliage and recover detail faster after disocclusion. Keep FSR 3.1 as a benchmark.

## 2.6 · External Upscaling
Support Super Resolution Mod and DLSS Ray Reconstruction while keeping built-in reconstruction and denoising available.

**2.7+** TBD
