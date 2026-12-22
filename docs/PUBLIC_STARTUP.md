# SeetaCloud 公网启动（6008）

## 映射约定

实例文件 `/init/others/help` 中的 `AutoDLService6008URL` 证明以下映射：

```text
https://uu661606-dmt0dxw4vwtzt6wtss2etpe5hqzw4vpa-7966e824316e.weste.seetacloud.com:8443
    -> 0.0.0.0:6008
```

## 使用

```bash
cd /root/whisper-factory
bash start_public.sh       # 启动；重复执行不会重复启动
bash status_public.sh      # 本地和公网健康检查
bash stop_public.sh        # 只停止 6008 公网进程
```

公网脚本独立于原 `start.sh`：使用 `webui-public.pid` 和 `logs/webui-public.log`，因此不会误用或停止原 `7860` 开发进程的 `webui.pid`。

脚本默认在本机 `/api/health` 就绪后继续验证公网 `/api/health`。迁移实例时必须修改 `PUBLIC_URL`；仅在内网调试时可执行 `CHECK_PUBLIC=0 bash start_public.sh` 跳过公网检查。`PYTHON`、`PORT`、`HOST`、`PID_FILE`、`LOG_FILE` 和 `START_TIMEOUT` 也可通过环境变量覆盖。

## 验收

```bash
/root/miniconda3/bin/python -m pytest tests/test_public_launcher.py
curl -fsS http://127.0.0.1:6008/api/health
curl -fsS "$AutoDLService6008URL/api/health"  # 先 source /init/others/help
```

停止脚本校验 PID 的工作目录、Uvicorn 入口和端口；超时不强杀，防止误终止其他任务。
