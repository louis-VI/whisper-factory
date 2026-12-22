# GPU 兼容与安装

## 检测原则

代码不维护“显卡名称 → CUDA 版本”的硬编码表。训练、推理及公网 ASR 服务在加载模型前统一执行 `whisper_factory.gpu.assert_gpu_compatible()`：

1. CUDA 必须可用，禁止意外回退 CPU；
2. 从 `torch.cuda.get_device_capability(0)` 取得架构，例如 `8.9 → sm_89`；
3. 检查 `torch.cuda.get_arch_list()` 是否包含对应内核；
4. 在 GPU 上执行 32×32 BF16 矩阵乘法并校验结果，避免“能 import、不能计算”的假兼容。

默认安装版本为 **torch 2.7.1+cu128 / torchvision 0.22.1+cu128**。

| Compute capability | 架构 | 用户要求的代表设备 | 支持方式 |
|---|---|---|---|
| 8.9 | sm_89 | RTX 4060、RTX 4090 | 使用 cu128 构建并通过统一自检 |
| 12.0 | sm_120 | RTX 5090、RTX 6000D | 使用 cu128 构建并通过统一自检 |
| 其他 | 按实际检测 | 包括未来型号 | 内核匹配且 BF16 实测通过才允许运行；否则给出安装指引 |

未实际取得的设备不伪称已完成实机验证；本实例的验收证据记录在 `TEST_REPORT.md`。

## 安装

系统盘空间充足时：

```bash
cd /root/whisper-factory
bash scripts/install_gpu.sh
```

系统盘不足但 `/dev/shm` 充足时：

```bash
GPU_PACKAGE_DIR=/dev/shm/whisper-gpu-py312-cu128 PIP_TMPDIR=/dev/shm/whisper-gpu-pip-tmp bash scripts/install_gpu.sh
```

`GPU_PACKAGE_DIR` 使用 pip `--target` 安装，并向 Python `site-packages/99-whisper-factory-gpu.pth` 写入该目录；`PIP_TMPDIR` 同时承接 wheel 临时下载，`--no-cache-dir` 禁止额外 pip 缓存。二者均可通过环境变量覆盖。

`/dev/shm` 是内存文件系统，实例重启后会清空，但 `.pth` 和启动配置仍在。公网 `start_public.sh` 默认先自检，失败时自动调用安装器，再重新自检，因此重新执行同一启动脚本即可恢复。只有系统盘不足时才需要上述两个目录变量；正常环境不应强制使用内存安装。

## 自检输出

```bash
/root/miniconda3/bin/python /root/whisper-factory/scripts/check_gpu.py
```

成功输出包含 GPU 名称、compute capability、所需 `sm_*`、torch/CUDA 版本及 `bf16_smoke: passed`。失败时进程非零退出，训练不会先加载约 1GB 模型再在 step 0 崩溃。
