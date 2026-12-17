# Voxel tracing on 2.0, December 17, 2026

Keep the conservative model-quad filter in `3d771988ce0269f524cdf4f9305e8de1ed5c4795`.
The comparison starts at `2.0/dev@b2fe9c483668c89c6a5c27bf2ba1e4c292eb62a0`. On the non-cube input the
initial pass took 7.75% less GPU time. The measured GI and terrain-shadow work together took 2.84% less.
The benefit depends on the number and size of the models reached by rays.

## Decision and measurement boundary

The four-hour window was 06:58:08–10:58:08 UTC, including admission waits. The experiment used
`Alpha-Piscium-25` on `2.0/voxel-tracing-4h` and the shared 1.21.11-Vibris client, PID 6496.
The loaded Iris version was `1.10.6-vibris.3+mc1.21.11`. Hardware was an NVIDIA GeForce RTX 3080 Ti
with driver 617.42. The scheduler reported MANAGED and priority 5 on the measured jobs.
All confirmation arms used the default pack settings at 1280×720, including 64 grid bricks per axis,
the 16,384 brick pool, radiance cache, path guiding and seven spatial reuse candidates.

A is the original package and B is the selected package. Each scene used an ABBA group and a separate
BAAB group. Each arm applied the scene, reset temporal state, warmed 196 frames, measured 16 frames,
waited 72 frames and measured 16 more. Each package contributed 128 samples per scene. Use the
arithmetic mean of all samples. Subtract B from A in each adjacent pair, regardless of run order.
A positive value means time saved. The pilot groups are separate.

| Scene | Initial C21, A → B (ms) | GI, A → B (ms) | GI + terrain shadow, A → B (ms) | Saved (ms) |
|---|---:|---:|---:|---:|
| non-cube-1-720p | 3.3260 → 3.0684 | 6.6798 → 6.4269 | 8.8007 → 8.5507 | 0.2500 |
| basilica-1-720p | 2.4055 → 2.3339 | 5.9121 → 5.8371 | 7.2588 → 7.1846 | 0.0742 |
| night-gi-1-720p | 3.0764 → 2.9967 | 6.4999 → 6.4244 | 8.5764 → 8.5006 | 0.0759 |
| mirror-room-1-720p | 1.3794 → 1.3748 | 3.6554 → 3.6480 | 4.0450 → 4.0345 | 0.0104 |

| Scene | First job and order | First two savings (ms) | Repeat job and order | Repeat savings (ms) | Mean of paired arm medians (ms) |
|---|---|---:|---|---:|---:|
| Non-cube | `37779410` ABBA | 0.2647 / 0.2761 | `c1fd0559` BAAB | 0.2530 / 0.2064 | 0.2500 |
| Basilica | `590a486d` BAAB | 0.0682 / 0.0692 | `65346c38` ABBA | 0.0802 / 0.0791 | 0.0765 |
| Night | `38668bc8` ABBA | 0.0615 / 0.0734 | `bab81453` BAAB | 0.1092 / 0.0596 | 0.0804 |
| Mirror | `49355e50` BAAB | 0.0064 / 0.0052 | `6fc6fb74` ABBA | 0.0157 / 0.0145 | 0.0084 |

C21 denotes `composite21`, the initial GI fallback. The GI subtotal uses the 29 programs from the
[previous GI study](2026-11-27-gi-tracing-4h.md), six probe programs (`begin4_a`, C2, C3, C12, C13, C16),
`begin1` and shared Hi-Z C2_a. Each program ID contributes once.
The combined measurement includes solid and translucent shadow terrain. Compute aggregates
overlap the program timers. For the median cross-check, sum samples of matching index before taking an
arm median. The receipt has 16 samples per selected program and draw in each burst.
These timers exclude unmeasured raster work, scheduling gaps and presentation. They cannot establish
a full-frame or FPS change.

| Savings in ms | C21 | Legacy 29 | Tree build | Cache | C29 + C30 | Probes | Shared | Terrain shadow | All timed compute + terrain shadow |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Non-cube | 0.2576 | 0.2534 | −0.0001 | −0.0018 | −0.0015 | −0.0004 | −0.0002 | −0.0028 | 0.2559 |
| Basilica | 0.0716 | 0.0766 | 0.0003 | 0.0031 | 0.0005 | −0.0004 | −0.0012 | −0.0008 | 0.0736 |
| Night | 0.0797 | 0.0768 | 0.0002 | 0.0012 | −0.0014 | −0.0003 | −0.0010 | 0.0004 | 0.0769 |
| Mirror | 0.0046 | 0.0070 | 0.0003 | 0.0023 | −0.0008 | 0.0005 | −0.0001 | 0.0031 | 0.0159 |

Columns overlap. Tree build covers prepare2, prepare4 and prepare5. Cache covers C14, C15, C17 and C18.
The last column substitutes every measured compute program for the 37-program set. Individual program
results and raw samples are in `aggregate17.json` and `samples17.csv`. Outside C21, the rest of the
combined measurement cost 0.0076 ms more on non-cube and 0.0038 ms more at night. It cost 0.0026 ms
less in the basilica. The first table already includes these differences.

### Drift and one-time costs

GPU clocks in confirmation samples were 1950–1980 MHz. The first groups had little observed external
activity. The repeat groups also saw the Windows compositor and desktop clients. For each metrics call
the monitor integrated non-game 3D and compute engine time over the call window. These percentages
cover processes registered at monitor start and can miss later arrivals. The analysis keeps the observed timings
and all 16 pairs without adjustment.

| Scene | First group external A / B (%) | Repeat A / B (%) | Largest absolute camera terrain drift (ms) | Saving using only pairs with two shader reloads (ms) |
|---|---:|---:|---:|---:|
| Non-cube | 0.010 / 0.014 | 0.700 / 0.527 | 0.0012 | 0.2588 |
| Basilica | 0.006 / 0.004 | 0.802 / 0.733 | 0.0075 | 0.0742 |
| Night | 0.005 / 0.004 | 1.029 / 1.082 | 0.0151 | 0.0853 |
| Mirror | 0.006 / 0.006 | 0.723 / 1.102 | 0.0150 | 0.0110 |

The first repeat pair in the basilica, night and mirror groups moved the solid camera terrain sentinel by
+0.0075, +0.0151 and −0.0150 ms respectively. The quieter first groups saved 0.0687, 0.0674 and 0.0058 ms.
The mirror effect is comparable to drift. Treat it as neutral. The two mirror group means both favor B.

The third arm reused the just-loaded shader in every group. That leaves 12 real shader reloads and four
reuses per package. The median shader reload span was 0.739 s for A and 0.847 s for B. The first load of
the new B package took 11.665 s, including compilation. Subsequent B reloads were below 1.57 s.
The reload span mixes setup with host and driver work. No query isolated setup22. The extra image is
108 × 4096 R32UI (1,769,472 bytes) plus one sampler in C21. It is initialized once at pack load and
has no per-frame clear. No SSBO or dispatch slot was added.

## Why filter model quads

[November's renderer profile](2026-11-28-whole-renderer.md) put C21 at 3.411 ms in the non-cube scene
and 2.439 ms in the basilica. In the first new workload captures, non-cube rays reached 1.317 million
models in 17.1 million traversal steps. The basilica took 29.8 million steps but reached only 0.516 million
models. A short traversal can be expensive when several transparent faces need exact tests.

The [setup producer](../../shaders/pass/setup/ClearVoxelFaceTexcoords.comp.glsl) reads the existing
two RGBA8 texels per quad. Each word covers 32 consecutive quads. The next row starts 16 quads later.
Each axis has 36 columns for all closed ranges of eight bins. A word retains faces whose projected
extent intersects the requested range. The two extreme bins extend beyond the unit block.

After model rotation and directional box pruning, [C21](../../shaders/techniques/voxel/VoxelAlphaTest.glsl)
projects both ends of the remaining ray segment. The [lookup](../../shaders/techniques/voxel/VoxelQuadMasks.glsl)
pads each projection by `1e-4 + 4e-6 * max(abs(local origin components))` and intersects three words.
The exact loop visits retained bits in increasing texture order. It shifts in ones past a word boundary
and tests every remaining quad at index 32 or higher. This matters for 4,638 directional axis-aligned
headers that reach beyond the first word, including 1,972 with over 32 quads. The largest has 45.

The closest search still lets a later equal-distance quad win. When alpha rejects it, earlier indices
at that same distance remain eligible before any farther hit. General faces, visibility, tree construction,
the 256-step initial budget, hybrid arbitration, grid exit, PDF and queue layout keep their original rules.

| Captured rays | Axis quad calls, before → after | Subgroup visits, before → after | Segments querying masks |
|---|---:|---:|---:|
| Non-cube | 8,287,030 → 2,896,378 | 2,181,915 → 1,085,922 | 832,957 |
| Basilica | 2,305,640 → 728,900 | 731,244 → 316,782 | 374,778 |

These are functional OpenGL counters for the eight-bin, stride-16 prototype in `slab-work.json`.
Each visit is one active subgroup execution of an intersection. The prototype read two texels per axis. The
production table combines both bounds in one word per axis, reducing six reads per query to three.
The counts describe work, with no hardware cache or transaction assumptions. On the three captured
inputs, host replay of the final source including
general quads reduced exact tests from 8.545 to 3.155 million, 2.380 to 0.803 million and 5.576 to
3.709 million respectively for non-cube, basilica and night.

### Other routes and counterexamples

A reconstructed tree test used 4,492,800 rays, including integer corners and short budgets.
Skipping an empty octet by replacing all three next crossing planes changed 75,291 terminal records.
Counting duplicate crossings once still changed 50,254. Keeping untouched planes matched this proxy.
It omits actual alpha and screen arbitration. The safe traversal variants, queue layouts, fused and
split fallback passes and leaf tests were screened on saved workloads. Only the following three
combined pilots advanced to the paired 720p timing screen.

| Pilot package | Non-cube saving (ms) | Basilica saving (ms) | Decision |
|---|---:|---:|---|
| `0b36274ce` intervals and local visibility bins | 0.2592 | 0.0635 | Keep the intervals. C29 + C30 changed by +0.0024 and −0.0006 ms. |
| `5b9deb298` predicated axes and global visibility bins | 0.0340 | −0.0008 | C21 saved 0.1114 and 0.0352 ms. C30 cost 0.0770 and 0.0401 ms more. |
| `5ee98db39` initial direction grouping | 0.0220 | −0.0464 | The basilica regression outweighed the small non-cube gain. |

Jobs `13873628` and `ee638e71` each ran six adjacent pairs. External load samples are unavailable for
the first nine non-cube pilot arms. The two-component pilots measure each combination as a unit.
The selected single change used fresh pairs and added night and mirror as independent inputs. There
is no timing claim for the remaining replay-only variants. Night still spends 2.997 ms in C21 and
0.801 ms in C30. The basilica still has long traversal tails.

## Image quality and trajectory

The comparison shaders run the reference immediately before C21 on the same ray inputs, then compare
the emitted candidate. The 12 raw words include hit status, material, remaining level, last distance,
Morton position, axis, position, normal and grid interval. Other checks cover packed geometry,
screen-only flags, unfiltered FP16 radiance, queue ownership and spatial visibility.
A baseline self-comparison passed. In `07c7cd07` the deliberate faults produced 55,726,710 raw trace
differences, 48,112,950 color differences and 20,904,834 visibility differences. Diagnostic passes
are absent from the timing packages.

| Primary diagnostic job | Frames | Traces | Spatial items | Grid exits | Traced motion frames out of 9 |
|---|---:|---:|---:|---:|---:|
| Non-cube `fcda51ca` | 206 | 179,366,133 | 66,975,905 | 25,077,171 | 9 |
| Basilica `1661275e` | 162 | 146,987,528 | 46,767,489 | 311,738 | 5 |
| Night `91733878` | 200 | 172,761,804 | 97,860,949 | 24,919,390 | 9 |
| Mirror `cba804c9` | 162 | 147,945,721 | 22,783,344 | 36,135 | 0 |

The four jobs cover 647,061,186 initial traces and 234,387,687 spatial items. The comparison found zero
raw trace, geometry, candidate color, queue coverage or visibility mismatches. For
`length(B.rgb − A.rgb) / max(length(A.rgb), 1e-6)`, P99 and maximum were zero and 0% exceeded 1%.
All 62,512 exhausted traces were in the basilica and matched. The counter ring covered 23 moving
frames with 20,133,527 traces. Capture latency overwrote four basilica and all nine mirror motion
rows before readback. Mirror evidence covers stationary and post-motion states. A separate off-grid
night input (`d5b18139`) had only 408 grid entries. All matched, including one budget exhaustion.

The normal distance categories left 55 samples unclassified in the four groups. A wider check in the
first three scenes accounted for their 17 such samples as small negative distances, identical between
versions. The shorter mirror probe only establishes equality for its 38 unusual samples. An attempted
standalone alpha preset timed out waiting for stable scene data. It contributes no acceptance samples.

A separate host test (`gridplane17.py`) started 221,184 grazing rays exactly on planes between empty
cells and neighboring full cubes in the three saved grids. Both versions returned identical words.
All 104,316 negative hit distances in this deliberately biased set equaled the residual from multiplying
the plane by the reciprocal direction in an FMA after rounding the opposite product in `tOrig`.
This reproduces one way to get a signed distance on the unchanged full-cube path. The GPU counters do
not identify which inputs produced the original 55 samples.

### Normal, uninstrumented captures

Jobs `40c77f8a` and `84bffa02` captured 16-bit display PNGs after 144 warm frames, during the same
nine-frame excursion (1.5 blocks and 14° yaw), on return and after 40 more frames. Camera poses and
shader times matched. Separate loads have different stochastic histories. Compare their normalized
RGB RMSE with repeats of each package. These display-space differences are distinct from the same-frame
comparison above.

| Scene and pose | Adjacent A/B RMSE | A/A | B/B |
|---|---:|---:|---:|
| Non-cube still | 0.01865 / 0.01818 | 0.01966 | 0.01856 |
| Non-cube turn midpoint | 0.07772 / 0.05718 | 0.10323 | 0.07891 |
| Non-cube settled | 0.01936 / 0.01891 | 0.01949 | 0.02058 |
| Basilica still | 0.01642 / 0.01466 | 0.01606 | 0.01524 |
| Basilica turn midpoint | 0.09864 / 0.10397 | 0.09213 | 0.10326 |
| Basilica settled | 0.01540 / 0.01907 | 0.01719 | 0.01648 |

Railings, lamps, shadowed floors, chandeliers and arches showed no consistent new light leaks on
inspection. The fast turn is noisy in both versions. Across the two repeat runs, mean absolute
frame-to-frame display luma changes during the turn were 0.1095 / 0.1034 (A) and 0.1065 / 0.1053 (B)
for non-cube, 0.1226 / 0.1244 and 0.1217 / 0.1239 for the basilica. The grid-16 and spatial-reuse-off
non-cube pairs in `fcda51ca` had RMSE 0.01736 and 0.01773. All 442,368 mask words matched an independent
integer construction on default, grid-16 and reuse-off loads.

The first night capture was much darker on A (RMSE 0.13374). Reversing the order in `0c6de3d2`
reproduced the dark state on B, including the initial repeat of B. There C21 took 2.04 ms and prepare2
about 0.077 ms. In the normal state A/A and A/B still-image RMSE were 0.02297 and 0.02105, and settled
RMSE was 0.01343 and 0.01382. All eight timed night arms were in the higher-work range
(C21 2.98–3.09 ms, prepare2 0.128–0.130 ms). The scene transition remains unexplained.
The archive preserves both states. There is no separate uninstrumented mirror image pair.

### Independent replay and deliberate faults

- The two exploration captures replayed through native OpenGL at 256 and 2,048 steps. The triangular
  interval prototype matched the reference at both limits. The original 256-step result also matched
  the recorded ray words. Increasing the budget affected 384 basilica rays, all exhausted at 256.
  At 2,048 steps 372 became hits and the other 12 exited. The selected change keeps the original limit.
- Three captures totaling 2,640,804 rays ran through the packaged scalar traversal and model routines on
  the host under both floating-point contraction modes and two UNORM decode spellings. A second CPU
  check compiled the packaged GLSL routines to SPIR-V and ran them on SwiftShader, with texture accesses
  adapted to buffer reads. Both backends agreed within each A/B pair at both budgets. The floating-point
  backends differ from NVIDIA on individual rays. Use the same-frame OpenGL comparisons for GPU identity.
- Zero-filling uncovered high bits changed 1,172 non-cube, 12 basilica and 497 night ray results in both
  CPU implementations. Dropping the tail beyond index 31 changed 192 non-cube results in the
  scalar test. These controls make the need for the fallback reproducible.
- Model-only stress on 98,983,936 generated inputs covered all 24 observed rotations and 16 possible
  group offsets. All results and ordered alpha attempts matched, including 5,834,973 equal-distance
  retries. The adversarial tests also narrowed accepted segments to a point. Across 140,965,363
  such intersections, including deliberately perturbed reciprocals and out-of-grid magnitudes, both
  overlapping words retained every tested hit. Removing endpoint padding failed this stress test.

## Reproduction and limitations

The [voxel contract](../../scripts/voxel-trace-contract.main.kts) at `7e4f856e3` covers the setup
dispatch, mask dimensions, clipped offsets, counts through 63 and the existing shadow flags. The
baseline script still expected four expressions from before the shadow flag move. Updating those
checks did not change the shadow shaders. Run `kotlin options.main.kts` then
`kotlin voxel-trace-contract.main.kts` under `scripts`. The generator left the tested shader tree intact.

Each ZIP was prepared by the project packager from a separate export of its source revision.
All 248 shader entries were compared with their Git snapshot and the native source hash at load.
Across 12 offline option combinations, including grid size, guiding, cache, spatial reuse, debug and
reference modes, only setup22 and C21 changed among 112 enabled program comparisons after preprocessing.
Offline link reflection with and without the NVIDIA macro found one extra sampler in C21 (23 to 24
in the default configuration) and one extra write image in setup22. These counts describe glslang's
reflection. Actual allocation on other drivers remains untested. For C15,
glslang rejected the existing NVIDIA subgroup broadcast index on both sides. The preprocessed vendor
branches matched and the portable shuffle branch compiled. Real NVIDIA loads used the original branch.

| Package | A | B |
|---|---|---|
| Shader snapshot | `813933519f0e4ab53e5836612ef4c3ea74dfa7a7` | `2914437912b35963b45a2785d90e5d04897c1ea9` |
| ZIP SHA-256 | `9f43b9dc481c59d73bd25b74ef304f2d042dc2eb96770f6122c1cac1f7ee8558` | `4594fbd9334293c98bc460b3bb5470b6db980f4651337132ee714e7b38d3b642` |
| Loaded source SHA-256 | `d13d1315a00f90b9af58cc78863e6c4b739d3947b8b96d1ad55ec3da2446fc9d` | `4ceaa1014c038eab4b94ac4ba535b7f21406222a2ad4ec66921d0cfc28741f8f` |

The 29 successful jobs report 1,492.118 s queued in total. The initial admission timeout separately
took 900.206 s from submission to terminal reply. An unadmitted standalone timing request was withdrawn
after about 147 s. The shared GPU guard waiting for free memory while the game held that memory delayed
the basilica pilot (660.027 s queued). After the handoff, existing reservations continued between groups.
The last job finished and restored the client at 09:18:13.750 UTC. Subsequent work was offline.

The primary checkout retains `builds/voxel-tracing-4h-20261217/evidence.zip` and its SHA-256 sidecar.
The archive contains the tested packages, `experiments.bundle` relative to `b2fe9c483`, native job receipts,
scene inputs, raw captures, comparison scripts and rejected cases. Start with `README.md` in the archive.
`hybrid-pairs.csv` lists both arms of every acceptance pair. `qc17.json` covers the diagnostic windows,
`lifecycle17.json` records grouping and waits, and `jobs/play-*/artifacts` contains the normal frames.
The measurements apply to the tested hardware, presets and resolution.

<!-- vela:evidence {"run":"13351168-fa15-473a-b3cb-feaebc01b84a","path":"evidence.zip"} -->
