import java.util.Properties
import kotlin.io.path.Path
import kotlin.io.path.deleteIfExists
import kotlin.io.path.exists
import kotlin.io.path.inputStream
import kotlin.io.path.listDirectoryEntries
import kotlin.io.path.readLines
import kotlin.io.path.writeText

enum class ProgramType {
    SETUP, BEGIN, SHADOWCOMP, PREPARE, DEFERRED, COMPOSITE;

    override fun toString(): String {
        return name.lowercase()
    }
}

val shadersPath = Path("../shaders")

fun generateSsboLayout(): Map<String, Int> {
    val config = Properties()
    val configPath = Path("config.properties")
    if (configPath.exists()) configPath.inputStream().use(config::load)
    val javaHome = config.getProperty("JAVA_PATH")?.takeIf { it.isNotBlank() } ?: System.getProperty("java.home")
    val javaExe = if (System.getProperty("os.name").startsWith("Windows")) "java.exe" else "java"
    val header = shadersPath.resolve("base/SsboBindings.glsl")
    val generation = ProcessBuilder(
        Path(javaHome, "bin", javaExe).toString(), "-jar", "shadesmith.jar", "--ssbo-layout",
        shadersPath.toString(), header.toString(), "ssbo.shaders.properties"
    ).inheritIO().start()
    check(generation.waitFor() == 0) { "Shadesmith failed to generate SSBO allocations" }
    val binding = Regex("""#define SSBO_BINDING_([A-Z][A-Z0-9_]*) (\d+)""")
    return header.readLines().mapNotNull { line ->
        binding.matchEntire(line)?.destructured?.let { (name, index) -> name to index.toInt() }
    }.toMap()
}

@DslMarker
annotation class ProgramDsl

@ProgramDsl
class ProgramScope internal constructor(private val ssboBindings: Map<String, Int>) {
    private val indirectConfigs = StringBuilder()
    private val toggleCond = mutableMapOf<String, MutableList<String>>()

    operator fun ProgramType.invoke(block: PassCollectionScope.() -> Unit) {
        PassCollectionScope(this).block()
    }

    @ProgramDsl
    inner class PassCollectionScope(val pass: ProgramType) {
        private var index = 1

        fun pass(vararg shaderPaths: String, block: PassScope.() -> Unit = {}) {
            concurrent {
                shaderPaths.forEach { shader(it, block) }
            }
        }

        // Iris spends a render pass and a full barrier on every numbered slot. Dispatches that
        // share a slot skip both, so none of them may depend on another one's writes.
        fun concurrent(block: ConcurrentScope.() -> Unit) {
            ConcurrentScope("$pass${index++}").apply(block).build()
        }

        @ProgramDsl
        inner class ConcurrentScope(private val prefix: String) {
            private val shaders = mutableListOf<PassScope>()

            fun shader(shaderPath: String, block: PassScope.() -> Unit = {}) {
                shaders += this@PassCollectionScope.PassScope(shaderPath).apply(block)
            }

            // Iris stops at the first disabled lettered program, so only the unlettered program and
            // the trailing ones can carry conditions.
            internal fun build() {
                val (optional, always) = shaders.partition { it.condition != null }
                val conditions = optional.map { it.condition }.distinct()
                check(conditions.size <= 2) { "$prefix has more than two independently disabled programs: $conditions" }
                val trailing = optional.filter { it.condition == conditions.last() }
                val leading = optional - trailing.toSet()
                check(leading.size <= 1) { "$prefix has more than one leading disabled program" }
                (leading + always + trailing).forEachIndexed { index, shader ->
                    shader.build(if (index == 0) prefix else "${prefix}_${'a' + index - 1}")
                }
            }
        }

        @ProgramDsl
        inner class PassScope(private val shaderPath: String) {
            private var cond: String? = null
            internal val condition get() = cond
            private var indirect: Pair<Int, Int>? = null
            private val defines = mutableListOf<String>()
            private val constDefines = mutableListOf<String>()

            fun indirect(resource: String, offset: Int) {
                val bufferIndex = requireNotNull(this@ProgramScope.ssboBindings[resource]) {
                    "Unknown indirect SSBO $resource for $shaderPath"
                }
                indirect = bufferIndex to offset
            }

            fun cond(condition: String) {
                cond = condition
            }

            fun define(name: String, value: Any? = null) {
                defines.add(if (value != null) "#define $name $value" else "#define $name")
            }

            fun constDefine(name: String, value: Any? = null) {
                constDefines.add(if (value != null) "#define $name $value" else "#define $name")
            }

            internal fun build(passName: String) {
                indirect?.let { (bufferIndex, offset) ->
                    this@ProgramScope.indirectConfigs.appendLine("indirect.$passName=$bufferIndex $offset")
                }
                cond?.let {
                    this@ProgramScope.toggleCond.computeIfAbsent(it) { mutableListOf() }.add(passName)
                }

                val outputPath = shadersPath.resolve("$passName.csh")
                val text = buildString {
                    appendLine(
                        """
                        #version 460 compatibility
                        #define COMP 1
                        """.trimIndent()
                    )
                    if (defines.isNotEmpty()) {
                        defines.forEach(::appendLine)
                    }
                    if (constDefines.isNotEmpty()) {
                        appendLine("/*const*/")
                        constDefines.forEach(::appendLine)
                        appendLine("/*const*/")
                    }
                    appendLine()
                    appendLine("#include \"$shaderPath\"")
                }
                outputPath.writeText(text)
                println("$passName\t$shaderPath")
            }
        }
    }

    fun build() {
        Path("programs.shaders.properties").writeText(buildString {
            appendLine("# This file is generated by programs.main.kts. Do not edit this file manually.")
            appendLine("# ---------------------------------------------- Indirect Compute Passes -----------------------------------------------")
            appendLine(indirectConfigs)
            appendLine("# ------------------------------------------------------ Enabling ------------------------------------------------------")
            toggleCond.entries.asSequence()
                .filter { it.value.isNotEmpty() }
                .forEach {
                    appendLine("#if ${it.key}")
                    it.value.forEach { passName ->
                        appendLine("program.$passName.enabled=true")
                    }
                    appendLine("#else")
                    it.value.forEach { passName ->
                        appendLine("program.$passName.enabled=false")
                    }
                    appendLine("#endif")
                }
        })
    }
}

fun programs(block: ProgramScope.() -> Unit) {
    val ssboBindings = generateSsboLayout()
    ProgramType.entries.flatMap {
        shadersPath.listDirectoryEntries("$it*.csh")
    }.forEach {
        it.deleteIfExists()
    }
    ProgramScope(ssboBindings).apply(block).build()
    println("Updated program list")
}

programs {
    ProgramType.SETUP {
        pass("/pass/setup/InitGlobalData.comp.glsl")
        pass("/pass/setup/ClearRGBA32UI.glsl")
        pass("/pass/setup/ClearRGBA16F.glsl")
        pass("/pass/setup/ClearRGB10A2.glsl")
        pass("/pass/setup/ClearRGBA8.glsl")
        pass("/pass/setup/ClearR32F.glsl")
        for (mipLevel in 1..14) {
            pass("/techniques/parallax/MaterialDepthMip.comp.glsl") {
                constDefine("MATERIAL_DEPTH_MIP_LEVEL", mipLevel)
                constDefine("MATERIAL_DEPTH_MIP_WORK_GROUPS", maxOf(1, 1024 shr mipLevel))
                cond("defined(SETTING_NORMAL_MAPPING) && SETTING_PARALLAX_MODE != 0")
            }
        }
        pass("/pass/setup/ClearVoxelFaceTexcoords.comp.glsl")
        pass("/pass/begin/ClearVoxelData.comp.glsl") {
            constDefine("VOXEL_CLEAR_ALL", 1)
        }
    }

    ProgramType.BEGIN {
        val multiPassAllocator = "SETTING_VOXEL_GRID_SIZE > 16"
        concurrent {
            shader("/pass/begin/UpdateGlobalData.comp.glsl")
            shader("/pass/begin/ClearRTWSM.comp.glsl")
            shader("/techniques/atmospherics/air/lut/GenerateTransmittance.comp.glsl")
            shader("/pass/begin/VoxelAllocatorMP_Clear.comp.glsl") { cond(multiPassAllocator) }
        }
        concurrent {
            shader("/techniques/atmospherics/air/SliceEndPoints.comp.glsl")
            shader("/techniques/atmospherics/air/lut/GenerateMultiSctr.comp.glsl")
            shader("/pass/begin/ClearScreen1.comp.glsl")
            shader("/pass/begin/ClearScreen2.comp.glsl")
            shader("/pass/begin/ClearVoxelData.comp.glsl")
            shader("/pass/begin/RadianceCachePreClear.comp.glsl") { cond("defined(SETTING_RC_ENABLE)") }
            shader("/pass/begin/VoxelAllocatorMP_Remap.comp.glsl") { cond(multiPassAllocator) }
        }
        concurrent {
            shader("/techniques/atmospherics/clouds/amblut/Sample.comp.glsl")
            shader("/techniques/atmospherics/air/lut/GenerateSkyViewLUT.comp.glsl")
            // Both allocators replace the brick list that ClearVoxelData reads.
            shader("/pass/begin/VoxelAllocator.comp.glsl") { cond("SETTING_VOXEL_GRID_SIZE == 16") }
            shader("/pass/begin/VoxelAllocatorMP_PrefixSum.comp.glsl") { cond(multiPassAllocator) }
        }
        concurrent {
            shader("/techniques/atmospherics/clouds/amblut/Gather.comp.glsl")
            shader("/pass/begin/ClearEnvProbe.comp.glsl")
            shader("/pass/begin/InitThreadGroupTilling.glsl")
            shader("/pass/begin/ClearScreen3.comp.glsl") { cond("defined(VOXY)") }
            shader("/pass/begin/VoxelAllocatorMP_Assign.comp.glsl") { cond(multiPassAllocator) }
        }
    }

    ProgramType.PREPARE {
        pass(
            "/pass/shadowcomp/EvaluateShadowWaterNormal.glsl",
            "/pass/shadow/VoxelTreeBuilder.comp.glsl"
        )
    }

    ProgramType.COMPOSITE {
        val radianceCache = "defined(SETTING_RC_ENABLE)"
        val pathGuiding = "defined(SETTING_GI_PATH_GUIDING) && defined(SETTING_RC_ENABLE)"
        val clouds = "defined(SETTING_CLOUDS_CU)"
        val caustics = "defined(SETTING_WATER_CAUSTICS)"
        val spatialDenoiser = "defined(SETTING_DENOISER_SPATIAL)"
        val temporalAA = "defined(SETTING_TAA)"

        pass("/pass/composite/VoxyMerge.glsl") {
            cond("defined(VOXY)")
        }
        concurrent {
            shader("/pass/composite/EnvProbeUpdate1ReprojectScatter.comp.glsl")
            shader("/pass/composite/HiZGen.csh")
            shader("/pass/composite/GIDenoiserEdgeClassificationAndVolumetricsDepthLayers.comp.glsl")
            shader("/pass/composite/ShadowSampleSetup.comp.glsl")
            shader("/pass/shadow/VoxelTreePropagatorLower.comp.glsl")
            shader("/pass/composite/RadianceCacheTouch.comp.glsl") { cond(radianceCache) }
            shader("/pass/composite/EvaluateScreenPixelSize.comp.glsl") {
                indirect("GLOBAL_DATA", 96)
                cond(caustics)
            }
        }
        concurrent {
            shader("/pass/composite/EnvProbeUpdate2ReprojectDilate.comp.glsl") { define("PASS", 1) }
            shader("/pass/composite/GIDenoiserEdgeDilation.comp.glsl")
            shader("/pass/composite/GIDenoiserReproject.comp.glsl")
            shader("/pass/shadow/VoxelTreePropagatorUpper.comp.glsl")
            shader("/pass/composite/RadianceCacheAllocate.comp.glsl") { cond(radianceCache) }
            shader("/techniques/atmospherics/clouds/RenderVolumetric.comp.glsl") { cond(clouds) }
        }
        concurrent {
            shader("/pass/composite/ShadowSampleSSS.comp.glsl") { indirect("GLOBAL_DATA", 32) }
            shader("/pass/composite/EnvProbeUpdate2ReprojectDilate.comp.glsl") { define("PASS", 2) }
            shader("/pass/composite/CausticsPhotonTrace.comp.glsl") {
                indirect("GLOBAL_DATA", 80)
                cond(caustics)
            }
            shader("/techniques/atmospherics/clouds/ss/Accum.comp.glsl") { cond(clouds) }
        }
        concurrent {
            shader("/pass/composite/EnvProbeUpdate3ReprojectGather.comp.glsl")
            shader("/pass/composite/CausticsRemap.comp.glsl") {
                indirect("GLOBAL_DATA", 96)
                cond(caustics)
            }
            shader("/pass/composite/RadianceCacheReservoirUpdate.comp.glsl") {
                indirect("GLOBAL_DATA", 64)
                cond(radianceCache)
            }
        }
        concurrent {
            shader("/pass/composite/ShadowSample.comp.glsl")
            shader("/pass/composite/DOFFocus.comp.glsl") {
                cond("defined(SETTING_DOF) && !defined(SETTING_DOF_MANUAL_FOCUS)")
            }
            shader("/pass/composite/GIPathGuidePrepare.comp.glsl") {
                indirect("GLOBAL_DATA", 64)
                cond(pathGuiding)
            }
        }
        pass(
            "/pass/composite/DirectLighting.glsl",
            "/pass/composite/GIReSTIRInitalSampleHiZ.comp.glsl",
            "/techniques/rtwsm/IMapCollapse.comp.glsl"
        )
        pass(
            "/pass/composite/EnvProbeUpdate4ProjectCurrent.comp.glsl",
            "/pass/composite/EpipolarScatteringAir.comp.glsl",
            "/techniques/rtwsm/IMapBlur.comp.glsl"
        )
        pass("/pass/composite/GIReSTIRInitalSampleVoxelFallback.comp.glsl")
        pass("/pass/composite/GIReferenceAccumulate.comp.glsl") {
            cond("SETTING_GI_USE_REFERENCE > 0")
        }
        pass(
            "/pass/composite/GIReSTIRTemporalReuse.comp.glsl",
            "/pass/composite/EpipolarScatteringWater.comp.glsl"
        )
        pass("/pass/composite/GIReSTIRDuplicationMapDecorrelate.comp.glsl") {
            cond("defined(SETTING_GI_DECORRELATE)")
        }
        for (i in 0..<4) {
            pass("/pass/composite/GIReSTIRPairedSpatialReuse.comp.glsl") {
                define("PASS_INDEX", i.toString())
                define("PASS_BASE_SAMPLE_INDEX", (i * 7).toString())
                indirect("GLOBAL_DATA", 48)
                cond("defined(SETTING_GI_SPATIAL_REUSE) && SETTING_GI_SPATIAL_REUSE_COUNT > ${i * 7}")
            }
        }
        pass("/pass/composite/GIReSTIRPairedSpatialShade.comp.glsl")
        pass("/pass/composite/GIReSTIRSpatialReuseTrace.comp.glsl") {
            cond("defined(SETTING_GI_SPATIAL_REUSE)")
        }
        concurrent {
            shader("/pass/composite/GIDenoiserAccum.comp.glsl")
            shader("/pass/composite/GIPathGuideSplat.comp.glsl") { cond(pathGuiding) }
        }
        pass("/pass/composite/GIDenoiserAntiFireFly.comp.glsl") {
            cond("defined(SETTING_DENOISER_ANTI_FIREFLY)")
        }
        pass("/pass/composite/GIDenoiserGIMip.comp.glsl") {
            indirect("GLOBAL_DATA", 16)
        }
        pass("/pass/composite/GIDenoiserHistoryFix.comp.glsl")
        pass("/pass/composite/GIDenoiserBlur.comp.glsl") {
            cond(spatialDenoiser)
        }
        pass("/pass/composite/GIDenoiserPostBlur.comp.glsl") {
            cond(spatialDenoiser)
        }
        pass("/pass/composite/SSTStepDebug.comp.glsl") {
            cond("defined(SETTING_DEBUG_SST_STEPS)")
        }
        pass("/pass/composite/TranslucentBackComposite.glsl")
        pass("/pass/composite/TranslucentSST.glsl")
        pass("/pass/composite/TranslucentComposite.glsl")
        // Also separates the indirect arguments written above from the dispatch that reads them.
        pass("/techniques/rtwsm/GetWarp.comp.glsl")
        pass("/pass/composite/VolumetricLocalCompositeBreakFix.comp.glsl") {
            indirect("GLOBAL_DATA", 0)
            cond("defined(SETTING_DEPTH_BREAK_CORRECTION)")
        }
        concurrent {
            shader("/pass/composite/DOFPrepare.comp.glsl") { cond("defined(SETTING_DOF)") }
            shader("/pass/composite/VoxelDebug.comp.glsl") { cond("defined(SETTING_DEBUG_VOXEL_TRACE)") }
        }
        // TAAInput.glsl folds this conversion into the passes above when nothing needs the linear image.
        pass("/pass/composite/TAAPrepare.comp.glsl") {
            cond("defined(SETTING_DOF) || SETTING_DEBUG_OUTPUT == 1")
        }
        pass(
            "/pass/composite/TAAResolve.comp.glsl",
            "/techniques/rtwsm/Write2DWarp.comp.glsl"
        )
        pass("/pass/composite/FXAA.comp.glsl") {
            cond(temporalAA)
        }
        pass("/pass/composite/RCAS.comp.glsl") {
            cond(temporalAA)
        }
        fun bloomLevel(level: Int, direction: String, condition: String) {
            pass("/techniques/Bloom.comp.glsl") {
                constDefine(direction, 1)
                constDefine("BLOOM_PASS", level)
                cond("defined(SETTING_BLOOM) && $condition")
            }
        }
        for (level in 1..4) {
            bloomLevel(level, "BLOOM_DOWN_SAMPLE", "SETTING_BLOOM_PASS >= $level")
        }
        concurrent {
            shader("/techniques/Bloom.comp.glsl") {
                constDefine("BLOOM_DOWN_SAMPLE", 1)
                constDefine("BLOOM_PASS", 5)
                cond("defined(SETTING_BLOOM) && SETTING_BLOOM_PASS == 5")
            }
            // Levels 5 and deeper, down and back up to level 6.
            shader("/techniques/BloomTail.comp.glsl") {
                cond("defined(SETTING_BLOOM) && SETTING_BLOOM_PASS > 5")
            }
        }
        for (level in 6 downTo 2) {
            bloomLevel(level, "BLOOM_UP_SAMPLE", "SETTING_BLOOM_PASS >= $level")
        }
        pass("/pass/composite/PostComposite.comp.glsl")
        pass("/pass/composite/ExposureMip.comp.glsl")
        pass("/pass/composite/ExposureGather.comp.glsl") {
            cond("defined(SETTING_DEBUG_AE)")
        }
        // The final pass blends the overlays itself unless one of these debug views draws on top of them.
        pass("/pass/composite/OverlayComposite.comp.glsl") {
            cond("defined(SETTING_DOF_SHOW_FOCUS_PLANE) || defined(SETTING_DEBUG_TEXT_OUTPUT) || SETTING_DEBUG_OUTPUT == 4")
        }
    }
}
