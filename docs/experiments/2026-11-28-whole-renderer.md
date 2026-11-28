# Whole-renderer GPU measurements, 2026-11-28

On the RTX 3080 Ti, the selected shader tree reduced the measured interval from the first compute invocation through sampled final fragments by 0.379 ms in the 720p night scene and 0.434 ms in the 1080p Basilica. The implementation is `a7959d8de1bbd9e55241cde05fd535b5b37ebbed`. The native comparison package came from `b70e7382393c28dd7ce9d98306dc7f98131cdba9`. Both packages have all 247 shader entries in common, verified individually by SHA-256. Their loaded shader-tree digest is `df29a8acd1c9fc3534d549a04b79c27196668b3651c4c79b1b672c1d51f77617`.

The dedicated GPU and game window ran from 06:59:11 to 14:59:11 PST. Production measurements and camera comparisons used 1.21.11-Vibris with managed GPU priority. The source bundle, exact packages, native task IDs, normal images and logs are in the evidence archive named at the end of this record.

## Measuring the renderer

The baseline was the production ZIP built from `1b421ef36d272c9e8147f21403494d8df60a0b01`. Its SHA-256 was `12099190e5bcc13f6d640249814d5279ad3642deef469bac3f76c40b3e98affb`. The per-entry digest of its loaded shader tree was `ce1384574d25e86f757f66efb83858890d0ecf01cbb0ef900851994d733ce627`. Vibris ran Iris 1.10.6-vibris.3+mc1.21.11 in PID 52676 on an RTX 3080 Ti with NVIDIA driver 617.42. Each four-arm group reloaded the source, checked the actual shader tree, scene digest and full effective settings, and warmed the new state. The regular external GPU workload was left in place. The receipts retain the per-arm clocks, temperature, process-engine sampling coverage, unmodified solid terrain and timing distributions.

The widest measurement used two asynchronous OpenGL timestamps per ordinary `GameRenderer.render` invocation. These timestamps enclose engine work, terrain, shadows, shader-pack passes, HUD rendering and any GPU queue gaps inside the invocation. Swap/presentation and the gap between invocations lie outside this interval. A scoped JVM profiler observed the two installed Vibris render callbacks, harvested timestamp pairs asynchronously and restored both callbacks' original byte hashes at the end of each group. The query handles are released after each group. The inactive timing helper class stays loaded until the game exits. All timed production shaders in these groups are the release ZIP contents. Per-arm samples exclude reloads, GPU-metrics frames and a margin at both ends of each normal-frame burst. A four-arm baseline reload on Basilica gave 10.039, 10.065, 10.072 and 10.074 ms. A positive control added work at the end of the pack and measured penalties of 1.199 and 1.179 ms in opposite orders.

A separate device clock sampled the shader pack from the first `begin1` invocation to the latest point on a sparse grid of `final` fragments. A second positive control measured the same added work at 1.212 and 1.189 ms. The native Iris pass timers, the Windows per-process 3D-engine active time, and the normal host frame spacing provide attribution and drift checks. Enclosing Iris timers overlap. Their sum would double-count work. PresentMon recorded displayed intervals and GPU busy time during the early shadow-mipmap groups. Later the dedicated game was occluded. Its elapsed render time can still be measured with the GL timestamps, while its displayed frame interval during those groups is unavailable.

The opening 720p Basilica and non-cube passes put initial tracing at 2.439 and 3.411 ms, opaque shadow terrain at 1.338 and 1.987 ms, and deferred visibility at 0.530 and 0.688 ms. In the same order, opaque camera terrain took 0.347 and 0.343 ms, translucent terrain 0.020 and 0.039 ms, and cloud rendering 0.477 and 0.008 ms. PresentMon measured 10.769 and 12.630 ms of GPU busy time in the opening runs. Their median displayed intervals were 16.678 and 24.152 ms. The concentration of cost in shadows and tracing guided the larger changes.

## Changes retained through the local and independent screens

- Default shadow sampling needs depth level zero. Suppressing the two unused depth mip chains gave one bound level per depth target, down from eleven. Enabling the RTWSM debug option restored eleven on both targets. In the early physically presented comparison, this change alone reduced GPU busy time on Basilica by 0.165 and 0.267 ms and in the raster jungle by 0.014 and 0.152 ms.
- Setup now writes per-material full-cube, voxel eligibility, valid lookup and tint flags into the spare fourth word of directional-bounds octant six. Shadow vertices read that word in place of decoding three LUT entries. The six face-alpha lanes keep their pre-shadow lifetime. Tests compared 16,384 material slots and the existing directional boxes. Setup increased by about 0.002 ms once per package load. In the raster jungle, the incremental shader-pack intervals saved 0.035 and 0.043 ms per frame.
- Initial GI traces obtain the voxel result before the near screen search. The screen walk includes the world-space same-surface tolerance and a three-pixel projection margin when stopping beyond a known winner. It keeps the voxel and screen step limits. On the non-cube scene the original mean screen iterations were about 36.25 per covered ray, compared with about 32.67 after bounding the walk. Deferred spatial visibility uses 64 lanes per workgroup with the same queue entries. The 32-lane variant took longer in the local comparison.

## Paired results for the selected tree

| Input | Native job | Samples per arm | Base, ms | Selected, ms | Adjacent savings in execution order, ms |
|---|---|---:|---:|---:|---:|
| night-gi-1-720p | `c59237a7-2d07-40d6-bf87-f95698b3b316` | 1,104 | 11.247 | 10.869 | 0.430, 0.327 |
| basilica-1-1080p | `3380020c-dfa4-42e2-b7ee-cf46f0e3164e` | 736 | 17.265 | 16.831 | 0.364, 0.504 |

The two native groups measured shader-pack elapsed GPU time with the sparse device clock. Their identically instrumented derivatives had loaded tree digests `1373acaf579441ac8015a204cc329d003e46760695704e0c07629bd67e389f35` and `e8df5077efefda073bbb95a6435c895e0b56619bc3b5b594d306101a797c00ff`. The normal and motion comparisons loaded the stock packages. The clean source package SHA-256 was `f9a9ed1a2c0e11a99b3ed2d198e6aebef5387a5427c501f2730548bed6500c4a`. Physical display timing was available for the earlier mip-only comparison. The complete selected tree has no end-to-end presentation measurement. The following individual Iris medians and external sentinels correspond to the same four arms as the sparse clock. Values in each cell are baseline and candidate milliseconds.

| Stage or sentinel | Night, 720p | Basilica, 1080p |
|---|---:|---:|
| Terrain solid sentinel | 0.326 / 0.326 | 0.426 / 0.425 |
| Solid shadow terrain | 1.949 / 1.942 | 1.342 / 1.331 |
| Shared Hi-Z | 0.080 / 0.079 | 0.179 / 0.175 |
| Direct lighting | 0.110 / 0.110 | 0.250 / 0.251 |
| Radiance-cache update | 0.417 / 0.423 | 0.836 / 0.834 |
| Initial GI tracing | 3.224 / 3.088 | 5.657 / 5.539 |
| Queued visibility | 0.916 / 0.803 | 1.334 / 1.166 |
| Screen-space translucency | 0.085 / 0.086 | 0.093 / 0.092 |
| TAA resolve | 0.077 / 0.077 | 0.162 / 0.162 |
| Final | 0.019 / 0.019 | 0.033 / 0.033 |
| Process 3D-engine active time per frame | 6.492 / 6.367 | 9.958 / 9.644 |
| Normal host frame spacing | 18.055 / 18.057 | 21.563 / 21.080 |

Across individual arms the GPU ran at 1,965–1,980 MHz on Night and 1,920–1,935 MHz on Basilica. Opaque geometry, translucency and TAA stayed within 0.002 ms of their original medians. At 720p the cache stage increased by 0.006 ms. The measured pack interval includes those transfers. Host frame spacing in the night scene was unchanged at this precision.

## Image and motion controls

Each scene was loaded independently in baseline, candidate, baseline order. The camera turn used the same poses and frame count each time. Relative error uses the Euclidean RGB difference divided by the larger of the reference RGB norm and 0.01, with display RGB8 normalized to [0, 1]. Each cell gives the candidate comparison followed by the independent baseline reload. Values are percentages.

| Scene | Camera | Relative RGB P99 | Maximum | Pixels above 1% | Mean absolute RGB, in 8-bit code values |
|---|---|---:|---:|---:|---:|
| shadow-forest-1-720p | still | 14.40 / 14.25 | 135.26 / 162.81 | 54.91 / 54.70 | 1.13 / 1.13 |
| shadow-forest-1-720p | motion | 55.03 / 55.32 | 1390.20 / 1366.08 | 41.12 / 40.55 | 1.41 / 1.34 |
| shadow-forest-1-720p | settled | 12.48 / 12.82 | 191.11 / 241.05 | 52.86 / 54.85 | 1.00 / 1.06 |
| non-cube-1-720p | still | 28.36 / 27.69 | 248.06 / 269.18 | 95.45 / 95.34 | 2.81 / 2.86 |
| non-cube-1-720p | motion | 277.29 / 203.65 | 8017.79 / 7315.91 | 73.47 / 73.17 | 7.06 / 7.42 |
| non-cube-1-720p | settled | 37.60 / 39.91 | 382.50 / 420.78 | 95.00 / 95.16 | 3.26 / 3.36 |

The mean absolute difference between successive-frame RGB changes, in 8-bit code values, was 2.565 / 2.434 on shadow-forest-1-720p, 10.823 / 11.539 on non-cube-1-720p.

| Same-frame diagnostic on moving camera | Captured frames | Covered rays, lower bound | Different hit or visibility decisions | Different radiance or visibility output | Native job |
|---|---:|---:|---:|---:|---|
| Initial GI, non-cube | 10 | 9,180,000 | 0 | 0 | `294073f8-27c7-47de-aea2-0559c3f89ec2` |
| Spatial visibility, night | 10 | 2,703,099 | 0 | 0 | `ccb4dabe-b0f0-44fe-833e-35c09bb8e160` |

The native comparison ran the original query and the optimized query on the same ray. Positive controls detected deliberately changed results. The two independent normal camera runs agreed on all nine reported camera poses per scene. The non-cube turn has a larger P99 tail than its independent baseline turn. Its worst A/B pixel changed from RGB (3, 1, 0) to (144, 151, 148), with a dark denominator. Its A/A maximum also came from a near-black reference, (1, 1, 1). The motion MAE was 7.06 for A/B and 7.42 for A/A. Full per-frame tails and brightness bins are retained. Phase correlation on the retained non-cube images placed the full-frame shift below 0.01 pixel. The 90th percentile over accepted image patches was below 0.06 pixel in each comparison. The relative-error tail in the turn remains visible in the table.

## Other mechanisms and counterexamples

- A later combined tree with a separate surface-depth layout measured 12.666 to 12.245 ms in the 720p forest and 11.486 to 11.037 ms in the 720p night scene at the enclosing GameRenderer boundary. The normal GPU clock validated this larger interval with both A/A and added work. These figures belong to the combined tree. The original-layout release uses the sparse-clock results above.
- A compact depth atlas changed about 680,000 addressed outputs in the adversarial fractional-footprint test. A split full-precision leaf changed 33,299 on a tile edge. A replacement carrying the low seven view-depth bits and the geometric normal in the duplicate leaf channel passed the hardware sampling comparisons, including mip and edge cases. It also recovered the original depth in 491,152,998 tested binary32 values. Its thin-geometry and Basilica pilots saved 0.044 / 0.053 and 0.056 / 0.084 ms over its immediate parent. Whole-release timing and moving-image confirmation for the combined replacement remain open.
- Subgroup partitioning of equal shadow-importance addresses reduced jungle atomic writes from 3.99 million to 2.82 million and forest writes from 1.60 million to 1.33 million. Readback compared the actual consumer against scalar results and detected a perturbed positive control. Parent-relative full-render savings ranged from 0.002 to 0.081 ms. The final combined package still needs independent confirmation.
- Fusing lighting passes C12a and C13a added about 0.318 ms. Fusing proposal setup with C21 added 0.206–0.208 ms. A glass combination saved 0.003–0.004 ms locally while process-engine time increased by 0.47–0.57 ms. Moving the final overlay into C75 changed 86,678 RGB8 ramp pixels and its timing changed sign on reversed order. The original paths remain in the release.
- A caustic photon reuse pilot saved 0.015–0.016 ms across its five local stages while the process-wide metric increased by 0.302–0.435 ms. The 32-entry texture and SSBO cloud hash pilots added 0.041–0.054 ms to the selected cloud stages.
- A separated, lower-precision intersection pyramid saved about 0.07 ms in its native pilot. Rebuilding the packaged SPD pyramid on captured geometry exposed changed screen hits even at a 4,096-step reference budget. Across six ray sets the outward-half implementation changed 562–2,849 eligible hits per 1080p input and 302–874 per 720p input. The float tie resolver also changed hits. In a separate driver test on 524,288 endpoints, comparing the pack/unpack round trip in floating point missed 190,458 outward adjustments. Integer comparisons recovered every outward endpoint. Storing ordinal half or truncated binary32 keys in R32UI and doing an exact lookup on ties preserved all decisions on both inputs. Its consumer was slower than the original full-precision query. The audited runs set and read back sampler units and used nearest filtering on the integer texture.
- In a 32-step prefix-compaction experiment, a per-workgroup queue reduced the theoretical number of slow lanes. On captured non-cube and night depth, rerunning the prefix increased median standalone time by 0.131 and 0.046 ms. Saving the continuation instead cost 0.235 and 0.081 ms. In a separate test, packed physical voxel leaves saved time with simplified leaf acceptance. With the packaged model, per-face UV, alpha and material intersection code, the packed traversal took longer on both inputs. All five traversal variants preserved the fixed- and high-budget outputs in the independent model test.
- The paired-axis RTWSM consumer matched 5,529,600 hardware-filtered values and took longer on coherent inputs. Sharing computations between the two denoiser lobes also increased runtime on captured material and radiance. The center-tap cache and a cheaper plane gate changed filtered pixels. These alternatives are retained with their raw measurements.

- The shadow-axis pilot stopped during an unrelated C5 program link. NVIDIA reported C9999 internal allocation failure and Iris started restoring its former pipeline. No timing from that incomplete group entered the results. At 12:31:51 PST, the driver failed while linking C5. During restoration, shader output threads waited in Windows file opens under the RAM-backed patched-shader directory. The group closed at 13:17:39. The accepted Core action was still cancelling during the subsequent checks. Offline driver comparisons continued on captured inputs. The run retains the native logs, failed group, action ID, stack snapshots and resource receipts.

## Replaying the C21 shading decision

Two independent August captures supplied view depth, geometric normals, camera transforms, voxel allocation, occupied material cells, face UVs and the block atlas. The November package supplied the traversal and current model LUTs. The night capture's occupancy footprint reproduced all 34,087,042 words of its recorded tree. On non-cube the upper tree agreed but the archived leaf disagreed with some allocated materials. Both arms used the same leaf reconstructed from those materials. The night input omitted screen material IDs. Non-cube supplied the original G-buffer with 353 distinct IDs. Standalone tests used a common alpha threshold of zero or 0.5 on observed faces. They moved the SPD extension directive before non-preprocessor tokens for direct desktop GLSL compilation.

With seeded rays and actual voxel arbitration, the selected tree matched the baseline on all 4,492,800 sampled lanes across the two inputs, at both native and 2,048-step budgets. The shortened one-step positive control changed decisions on both. Blindly skipping the near-screen test for occupied starts with a zero normal changed eight decisions on non-cube and two at night. Qualifying the skip by the projected footprint preserved these inputs. The native selected tree keeps the original arbitration.

On the full 1920×1080 non-cube input, C20 generated directions using its packaged material decode, Fresnel model, blue-noise textures and unguided sampling function. C21 consumed those proposals with the captured shadow depth, light vectors, atmospheric LUTs and material textures. With reference lighting, reset history and neutral voxel tint, 11,489,401 valid rays over six inputs matched exactly in both hit decision and pre-denoiser RGB. The one-step control changed 702,370 radiance values. The selected C21 shading workload saved a median 0.335 ms in this standalone test. Eliminating the lighting callbacks reversed the result on the quarter-density workload. This sensitivity to the consumer is one reason the integration uses the native pack timings above.

An additional full-density run bound the captured cache indirection, both reservoir sides and the environment probe to the current default lookup path, with temporal history reset. The experiment checked entry addressing, key, level, validity, reservoir and probe decode against the captured shader. C21 accepted 6,315,554 cache lookups. Across 11,489,401 valid rays, 0 hit decisions and 0 RGB triples differed. These standalone timings exclude C20, cache updates, temporal splats and game scheduling. The evidence includes independent normal-camera runs from the dedicated game.

The package compiler linked C20, C21, C29 and C30 with spatial reuse enabled and disabled. Switching the option preserves the C20/C21 token streams, switches C29 and disables the C30 registration. A fresh complete game timing group with spatial reuse off and an enclosing render timer for the selected tree remain outstanding. Initial tracing remains the largest individually measured GI stage after the changes.

## Stock ReSTIR chain with spatial reuse on and off

The second standalone experiment ran the released C20, C21, C23, C25, C29 and C30 shaders at 1920×1080 on the captured non-cube input described above. Seven spatial proposals produced roughly 863,000 deferred rays per frame. With spatial reuse off, the package registered C20, C21, C23 and C29. Each arm cleared the transient state and ran four consecutive frames. The timings below use the last three. Two OpenGL timestamps enclose the first dispatch through the last dispatch and its memory barrier. Geometry, cache production, denoising, presentation, state reset and readback lie outside this interval.

| Spatial reuse | First frame | Baseline, ms | Selected, ms | Savings in adjacent pairs, ms |
|---|---:|---:|---:|---|
| On | 106 | 10.022 | 9.601 | 0.412, 0.357, 0.506, 0.430 |
| On | 196 | 11.033 | 10.668 | 0.385, 0.402, 0.361, 0.337 |
| Off | 106 | 7.631 | 7.414 | 0.221, 0.208, 0.212, 0.233 |
| Off | 196 | 8.552 | 8.395 | 0.151, 0.157, 0.164, 0.161 |

Across two independently launched contexts and four starting frames, all eight comparisons matched on packed diffuse and specular light, visibility hint, primary surface and temporal sample after the fourth frame. Every frame contained 2,073,600 pixels. Both the selected-versus-baseline and baseline-reload controls gave zero for relative RGB P99, maximum and fraction above 1%. These checks use identical offline inputs. The camera-motion results in the native game are reported separately above. See `stock-chain-noncube-matched.json` and `stock-chain-noncube-repeated.json`.

A separate camera-translation test reprojected up to 1,488,583 previous samples through C21. For the selected package, the destination and metadata of each source matched the baseline at all four translations. The order of colliding atomic writes can differ. Coalescing equal destinations within a subgroup increased C21 time by 0.011–0.026 ms. Suppressing every splat placed the upper bound on the work at 0.062–0.099 ms. Dropping a quarter of the eligible splats triggered the retained comparison. See `stock-c20-c21-noncube-temporal.json`.

Changing the C30 launch to indirect or persistent dispatch gave no repeatable chain gain across full queues and deterministic 1/16 and 1/256 subsets. Removing C29 direction grouping and appending by subgroup cost 0.115–0.148 ms per full chain in the two default-density inputs. Grouping by logarithmic hit distance saved 0.024–0.042 ms on four additional default-density starting frames. Its screen-space inputs came from the same archived scene. It remains a candidate for a second scene and native timing. See `stock-chain-noncube-schedule.json`, `stock-chain-bins-0.json` and `stock-chain-distance-repeat-0.json`.

## Reproduction

Use the base and selected packages with the listed scene names and unchanged default options. The native request and result for each group, arm order, package SHA-256 values, effective settings, camera poses and device samples are included. `experimental.bundle` and the package manifest retain discarded implementations and the exact package bytes or their verified binary deltas. `motion-tail-diagnostics.json` records the absolute colors associated with the relative-error tails. See `precursor-readback.json`, `rollup-stack-d.json`, `pre-freeze-qualified.json` and `quality-review-stack-d.json` for the identities and sampling boundaries. Additional reports include `research-ledger.json`, `joint-arbitration-noncube-proposal-lit-warm-full.json`, `spd-query-noncube-audit.json` and `release-options-coverage.json`. The build export is `builds/whole-render-8h-20261128/evidence.zip` in the main checkout.

<!-- vela:evidence {"run":"37b2681a-015f-4bf4-a4c7-62fc3e3b5b75","path":"evidence.zip"} -->
