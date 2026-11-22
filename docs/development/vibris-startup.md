# 使用 Vibris 验证 Alpha Piscium

1. 用实际检出的绝对路径作为 `worktree_root`，直接提交 `vibris_run_actions`、`vibris_run_matrix` 或需要游戏的 recipe。默认 MCP 复用在线实例，离线时自行启动专用实例并等待 Core。并发请求共享一次冷启动。
2. 异步提交后用返回的 `job_id` 调用 `vibris_job(operation="wait")`。记下实际加载的 pack 修订、场景、设置和受影响的 pass。`vibris_get_status` 用于只读查询，离线时不会拉起游戏，在线时也不会延长空闲时间。`vibris_ensure_runtime` 仍可显式调用。
3. 受管专用游戏在 Windows 私有桌面运行。最后一项真实作业完成并写回后，连续空闲约五分钟即保存退出。手动启动的实例保持原有生命周期。重启运行中的游戏或启动器须由用户明确授权。已有 stdio 连接若仍使用旧版 bridge，重新连接 MCP 或打开新的 Codex 连接；用 `codex mcp get vibris --json` 检查 bridge 及 `--startup-config`。

2026-12-01 默认部署为 MCP `782b5af559b4`、Fabric `42bc9c24cb23`、Iris `1.10.6-vibris.3+mc1.21.11`。两个 AP 工作树同时从离线提交时共用一个 JVM；实机 720p 截图正常，窗口只在私有桌面采到。491.182 秒的作业完成后，空闲约五分钟触发保存，307.604 秒时确认进程与 GPU 资源已释放。状态查询保持离线，下一次截图使用新 PID。[部署与回执](I:/code/vibris/build/private-runtime-20261201/cutover-v595/REPORT.md)

2026-11-21，配置好的专用实例从离线到就绪用时 17.516 秒。第二个客户端复用了同一个游戏进程。并发启动、超时重试和实例身份等 7 项测试通过。

2026-11-22，独立 WDDM 读回验证了专用游戏进程在空闲、执行真实 720p 作业、队列排空三个边界依次使用 Idle (0)、Realtime (5)、Idle (0)。CPU 调度类保持 Normal。有后台 GPU 负载时可以运行同场同配置的正反序配对，逐组记下背景负载和哨兵耗时。调度类读回只验证档位切换，有竞争时的计时稳定性需用重复配对判断。 [Vibris 部署版本的作业调度实现](https://github.com/Luna5ama/vibris/commit/25eec03c07195cb13ebcf7518975c20e9437db3a)
