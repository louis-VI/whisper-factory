import json

import torch


def _required_architecture(capability):
    major, minor = capability
    return f"sm_{int(major)}{int(minor)}"


def compatibility_error(capability, architectures):
    required = _required_architecture(capability)
    if required in set(architectures):
        return None
    supported = ", ".join(architectures) or "无 CUDA 内核"
    return (
        f"GPU 不兼容：设备需要 {required}，当前 PyTorch 仅包含 {supported}。"
        "请运行 scripts/install_gpu.sh（Linux）或 scripts/install_gpu.ps1（Windows）安装支持该架构的 PyTorch CUDA 构建（sm_89/Ada 架构请使用 cu126，cu128 官方 wheel 未包含 sm_89 内核）。"
    )


def _bf16_smoke():
    left = torch.ones((32, 32), device="cuda", dtype=torch.bfloat16)
    right = torch.ones((32, 32), device="cuda", dtype=torch.bfloat16)
    value = (left @ right).sum().item()
    if value != 32768:
        raise RuntimeError(f"BF16 自检结果异常：{value}")


def assert_gpu_compatible():
    """以真实 BF16 计算为唯一判定标准。

    arch list 仅用于诊断：sm_89（RTX 4060 Ti/4090 等 Ada 显卡）不在官方
    wheel 的预编译内核列表中，但可通过 PTX JIT 正常运行，因此只有实算
    失败才拒绝训练，避免误杀可正常工作的 GPU。
    """
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，已拒绝意外回退到 CPU")
    name = torch.cuda.get_device_name(0)
    capability = torch.cuda.get_device_capability(0)
    architectures = torch.cuda.get_arch_list()
    try:
        _bf16_smoke()
    except Exception as exc:
        detail = compatibility_error(capability, architectures)
        hint = f"{detail}" if detail else "请确认驱动与 PyTorch CUDA 版本匹配。"
        raise RuntimeError(f"{name}：CUDA/BF16 实际计算自检失败：{exc}。{hint}") from exc
    missing_kernel = compatibility_error(capability, architectures)
    return {
        "status": "ready",
        "gpu": name,
        "capability": ".".join(str(part) for part in capability),
        "required_architecture": _required_architecture(capability),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "bf16_smoke": "passed",
        "kernel_mode": "native" if missing_kernel is None else "ptx_jit",
        "warning": missing_kernel or "",
    }


if __name__ == "__main__":
    print(json.dumps(assert_gpu_compatible(), ensure_ascii=False, indent=2))
