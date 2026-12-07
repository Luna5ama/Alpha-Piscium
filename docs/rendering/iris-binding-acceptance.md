# Iris 1.10.4 绑定验收

`2.0/dev` 已合入受验的 SSBO 布局。[受验修订与原始记录](https://github.com/Luna5ama/Alpha-Piscium/blob/688cb0db70f9e56b35476933e4ea70e2a208a34e/docs/sc/development/iris-binding-acceptance.md)

基线 `5ba8718d4`，实现 `3e7f6be0`，冻结规格为 `a6867d91:docs/roadmap.md` 的 2.0 发布范围。绑定 3 先放面 UV、sprite key 与方向模型，再放砖元数据。绑定 5 先放双侧 RC 间接表、计数与活动索引，需要路径引导时追加统计区。绑定 6 独立存储 reservoir。屏幕步进调试数据位于绑定 2 的可选末段。原 9、10、11 已从声明、实际读写方和生成属性移除。Voxy 的 `colortex16/17/18` 专用目标沿用原分配。

独立游戏目录和镜面房间存档使用 Minecraft 1.21.11、官方 Fabric Iris 1.10.4、指定依赖 Sodium 0.8.2 和 Fabric Loader 0.19.3。Iris JAR 的 SHA-512 已对照 Modrinth 版本 `Q4YiZeCX`。开发机的 Sodium 0.8.4 声明与该 Iris 版本冲突，Fabric 拒绝了这次启动。成功样本使用镜面房间的相同机位，打开 `AP-compat`，直接从旧 Iris 管线读取缓冲对象及字节内容，并保存 1280 × 720 最终图。

| 实际设置 | 已分配体素砖 | RC 两侧活动数 | 绑定 5 的字节数 |
| --- | ---: | --- | ---: |
| RC、路径引导、法线贴图开启 | 137 | 18,847 / 18,935 | 69,206,032 |
| RC 和法线贴图开启，路径引导关闭 | 136 | 17,169 / 17,103 | 52,428,816 |
| RC 和法线贴图关闭 | 136 | RC 标识未初始化 | 52,428,816 |

同时启用时引导区 4,194,304 个 32 位字中有 4,013,064 个非零，RC 活动头含预期 magic。各组保留面/模型区、砖分配、reservoir 读回和最终图。关闭 RC 后的缓冲初值不用于判定缓存有效性。

现用 Iris 1.10.6-vibris.3 在作业 `07caffb3` 完成相同三组设置的实际编译、加载与渲染。在混合 GI `b59d5ef7` 上应用本次着色器差异，作业 `bbb18f15` 又验证了组合后的空间复用开关，补丁 SHA-256 为 `6730cefe8bb2022b57b6928ffc38fbb4c0d13580bfb858d685de8dd87d413b2b`。

Shadesmith 与 Kotlin 重新生成属性，ReSTIR-CV 布局检查通过。全量 ReSTIR-CV 脚本有四条时间及空间估计器断言失败，在原基线上复现相同四条。上述旧新版实机分别核对了该变更涉及的分配与使用路径。

本地验收归档 `binding-iris.zip` 保存旧版加载日志、只读探针、三组 GPU 回读和画面，以及现版设置回执与图像。SHA-256 为 `74d9bf75db6201007dc30ccd7bbae4f309de7874e7793403b9276dbff53fafbc`。

集成发布时还需检查成品 ZIP。Shadesmith 展平源码时只保留首次包含的文件。在初始采样中先包含路径引导，会把共享缓存类型包在引导开关内，关闭引导后 `composite21` 的缓存查询便无法编译。初始采样现在先包含缓存采样，再包含可选的路径引导。离线回归对成品的 `composite20–30` 逐一编译，覆盖 RC、路径引导和空间复用三个开关的八种组合。检查脚本与逐项结果位于项目的 `builds/release-2.0-input268/`。

实机复测使用 `77cb79df` 的成品 ZIP，SHA-256 为 `20e371adc958a4d5edfea1bdef7c155c27004db43ca1e39da75cb784eed8a44a`。官方 Iris 1.10.4 与 Sodium 0.8.2 在 720p 镜面房固定镜位保持 RC 开启，路径引导开、关两组均加载该包并连续出帧。绑定 5 分别读到 69,206,032 与 52,428,816 字节，两侧缓存计数均非零。每组两帧的漫反射与镜面 GI 均有非零输出，读回均为有限值。运行 `4eff3986-2e45-47fc-b636-62d6c833c2c2` 中对应的设置、读回与截图以 `mirror-on-preset`、`mirror-off-preset` 标记。同一包的真实 Voxy 远景见[混合 GI 验收](hybrid-gi-acceptance.md#20dev-集成包复测)。

## Shadesmith 自动绑定复验

工作树候选 `134ed931ddc43400202144b4bdee0d40e3c6fbe3` 使用 Shadesmith
`6bda459155b83693901caf5aace01b7659272d5a`，对照 `e3afa4caa` 的手工布局。官方 Iris 1.10.4
属性预处理器核对了 1,080 种设置组合。九个分配及九条间接调度与基线相同。还原绑定宏后的
198 个展开入口与基线一致，展开的 GI 入口通过 88 个编译用例。

在官方 Iris 1.10.4、Sodium 0.8.2 的 720p 镜面房机位以 Ultra 直接加载候选工作树。RC、空间复用
和法线贴图开启，RC 池为 262,144。引导开关两组的绑定 5 分别读到 69,206,032 与 52,428,816 字节。
四帧均读到四条非零间接命令和双侧 RC 活动。漫反射与镜面 GI 含正值且全图有限。

<!-- vela:evidence {"run":"db315285-2c8b-43a4-894d-77276ecc5b8a","path":"report.md"} -->

共享 Vibris 恢复后的作业 `25a2dd77-e311-4046-a1b6-ce53fc703f43` 加载同一着色器树的
`e6d6a21d`。实际 Iris 为 `1.10.6-vibris.3+mc1.21.11`。720p 镜面房确认 RC、路径引导和空间复用
开启，等待 12 帧后在第 166 帧出图。截图及哈希已复核。

<!-- vela:evidence {"run":"35a311df-cc8f-467b-9e29-1de3c0dae49c","path":"report.md"} -->

封存原件包括旧 Iris 的四帧 GPU 读回、两版实载日志与截图、共享任务回执及离线复核输入。
AP-10 槽位收尾时逐件核对 SHA-256 并转存到项目本机的 `.vela/local/evidence/ssbo-allocation-2-0/`。
[官方 Iris 验收](../../.vela/local/evidence/ssbo-allocation-2-0/db315285-2c8b-43a4-894d-77276ecc5b8a/report.md) · [共享 Vibris 验收](../../.vela/local/evidence/ssbo-allocation-2-0/35a311df-cc8f-467b-9e29-1de3c0dae49c/report.md) · [原件 SHA-256](../../.vela/local/evidence/ssbo-allocation-2-0/sha256.json)

<!-- vela:evidence {"run":"db315285-2c8b-43a4-894d-77276ecc5b8a","path":"Camera.java"} -->
<!-- vela:evidence {"run":"db315285-2c8b-43a4-894d-77276ecc5b8a","path":"check-expanded.py"} -->
<!-- vela:evidence {"run":"db315285-2c8b-43a4-894d-77276ecc5b8a","path":"check-layout.py"} -->
<!-- vela:evidence {"run":"db315285-2c8b-43a4-894d-77276ecc5b8a","path":"CheckOfficialProperties.java"} -->
<!-- vela:evidence {"run":"db315285-2c8b-43a4-894d-77276ecc5b8a","path":"End.java"} -->
<!-- vela:evidence {"run":"db315285-2c8b-43a4-894d-77276ecc5b8a","path":"expanded-compare.log"} -->
<!-- vela:evidence {"run":"db315285-2c8b-43a4-894d-77276ecc5b8a","path":"expanded-gi-matrix.json"} -->
<!-- vela:evidence {"run":"db315285-2c8b-43a4-894d-77276ecc5b8a","path":"layout-check.log"} -->
<!-- vela:evidence {"run":"db315285-2c8b-43a4-894d-77276ecc5b8a","path":"official-preprocessor.log"} -->
<!-- vela:evidence {"run":"db315285-2c8b-43a4-894d-77276ecc5b8a","path":"official-results/mirror-off-0.png"} -->
<!-- vela:evidence {"run":"db315285-2c8b-43a4-894d-77276ecc5b8a","path":"official-results/mirror-off-0.txt"} -->
<!-- vela:evidence {"run":"db315285-2c8b-43a4-894d-77276ecc5b8a","path":"official-results/mirror-off-1.png"} -->
<!-- vela:evidence {"run":"db315285-2c8b-43a4-894d-77276ecc5b8a","path":"official-results/mirror-off-1.txt"} -->
<!-- vela:evidence {"run":"db315285-2c8b-43a4-894d-77276ecc5b8a","path":"official-results/mirror-off-launcher.log"} -->
<!-- vela:evidence {"run":"db315285-2c8b-43a4-894d-77276ecc5b8a","path":"official-results/mirror-off-settings.txt"} -->
<!-- vela:evidence {"run":"db315285-2c8b-43a4-894d-77276ecc5b8a","path":"official-results/mirror-on-0.png"} -->
<!-- vela:evidence {"run":"db315285-2c8b-43a4-894d-77276ecc5b8a","path":"official-results/mirror-on-0.txt"} -->
<!-- vela:evidence {"run":"db315285-2c8b-43a4-894d-77276ecc5b8a","path":"official-results/mirror-on-1.png"} -->
<!-- vela:evidence {"run":"db315285-2c8b-43a4-894d-77276ecc5b8a","path":"official-results/mirror-on-1.txt"} -->
<!-- vela:evidence {"run":"db315285-2c8b-43a4-894d-77276ecc5b8a","path":"official-results/mirror-on-launcher.log"} -->
<!-- vela:evidence {"run":"db315285-2c8b-43a4-894d-77276ecc5b8a","path":"official-results/mirror-on-settings.txt"} -->
<!-- vela:evidence {"run":"db315285-2c8b-43a4-894d-77276ecc5b8a","path":"official-results/mod-sha512.json"} -->
<!-- vela:evidence {"run":"db315285-2c8b-43a4-894d-77276ecc5b8a","path":"official-results/pack.json"} -->
<!-- vela:evidence {"run":"db315285-2c8b-43a4-894d-77276ecc5b8a","path":"official-results/run.log"} -->
<!-- vela:evidence {"run":"db315285-2c8b-43a4-894d-77276ecc5b8a","path":"Probe.java"} -->
<!-- vela:evidence {"run":"db315285-2c8b-43a4-894d-77276ecc5b8a","path":"run-old-iris.py"} -->
<!-- vela:evidence {"run":"db315285-2c8b-43a4-894d-77276ecc5b8a","path":"vibris-first-response.json"} -->
<!-- vela:evidence {"run":"db315285-2c8b-43a4-894d-77276ecc5b8a","path":"vibris-retry-response.json"} -->
<!-- vela:evidence {"run":"db315285-2c8b-43a4-894d-77276ecc5b8a","path":"voxel-trace-baseline.log"} -->
<!-- vela:evidence {"run":"db315285-2c8b-43a4-894d-77276ecc5b8a","path":"voxel-trace-check.log"} -->
<!-- vela:evidence {"run":"db315285-2c8b-43a4-894d-77276ecc5b8a","path":"Watch.java"} -->
<!-- vela:evidence {"run":"35a311df-cc8f-467b-9e29-1de3c0dae49c","path":"capture-manifest.json"} -->
<!-- vela:evidence {"run":"35a311df-cc8f-467b-9e29-1de3c0dae49c","path":"capture-result.json"} -->
<!-- vela:evidence {"run":"35a311df-cc8f-467b-9e29-1de3c0dae49c","path":"capture-shader.log"} -->
<!-- vela:evidence {"run":"35a311df-cc8f-467b-9e29-1de3c0dae49c","path":"iris-runtime.log"} -->
<!-- vela:evidence {"run":"35a311df-cc8f-467b-9e29-1de3c0dae49c","path":"job-00000000.json"} -->
<!-- vela:evidence {"run":"35a311df-cc8f-467b-9e29-1de3c0dae49c","path":"job-events.jsonl"} -->
<!-- vela:evidence {"run":"35a311df-cc8f-467b-9e29-1de3c0dae49c","path":"job-request.json"} -->
<!-- vela:evidence {"run":"35a311df-cc8f-467b-9e29-1de3c0dae49c","path":"job-result.json"} -->
<!-- vela:evidence {"run":"35a311df-cc8f-467b-9e29-1de3c0dae49c","path":"job-state.json"} -->
<!-- vela:evidence {"run":"35a311df-cc8f-467b-9e29-1de3c0dae49c","path":"ssbo-shared-smoke-720p.png"} -->
