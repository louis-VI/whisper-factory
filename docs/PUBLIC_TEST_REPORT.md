# 公网启动验收报告

验收日期：2026-12-16（Asia/Shanghai）

| 验收项 | 结果 |
|---|---|
| 平台映射证据 | `/init/others/help`：`AutoDLService6008URL` 对应需求域名 |
| Shell 语法及执行权限 | PASS |
| 全量 pytest | **21 passed** |
| 6008 本地 `/api/health` | HTTP 200，`status=ready` |
| 公网 `/api/health` | HTTP 200，`status=ready` |
| 公网 `/` | HTTP 200，`text/html`，返回 Gradio 页面 |
| 重复执行 `start_public.sh` | PASS，复用同一 PID，不重复启动 |
| `stop_public.sh` / 再启动 | PASS，仅重启 6008 进程 |
| 原 7860 开发服务隔离 | PASS，PID 保持不变且存活 |

本次范围为公网启动、渲染和健康链路。当前 GPU 为 sm_120，而已安装 PyTorch 仅包含至 sm_90 的 kernel；因此本报告不将本次 Web 验收表述为 GPU 训练/推理验收。模型计算任务需先升级为支持 sm_120 的 PyTorch，或采用兼容计算环境。
