import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def test_public_scripts_are_valid_and_executable():
    for name in ("start_public.sh", "status_public.sh", "stop_public.sh"):
        path = ROOT / name
        assert os.access(path, os.X_OK), f"{name} is not executable"
        # 以字节方式通过 stdin 传给 bash，避免 Windows 文本模式把 \n 翻译成 \r\n 导致 bash 语法检查误报`n        subprocess.run(["bash", "-n"], input=path.read_bytes(), check=True, capture_output=True)


def test_public_launcher_uses_autodl_6008_mapping():
    script = (ROOT / "start_public.sh").read_text(encoding="utf-8")
    assert 'PORT="${PORT:-6008}"' in script
    assert "uu661606-dmt0dxw4vwtzt6wtss2etpe5hqzw4vpa-7966e824316e.weste.seetacloud.com:8443" in script
    assert "webui-public.pid" in script
    assert "logs/webui-public.log" in script
    assert 'uvicorn app:app' in script
    assert "/api/health" in script
