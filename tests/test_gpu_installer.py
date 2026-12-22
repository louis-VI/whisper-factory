import os
import subprocess
from pathlib import Path

import pytest


SCRIPT = Path(__file__).parents[1] / "scripts" / "install_gpu.sh"


@pytest.mark.skipif(os.name == "nt", reason="Linux installer integration test")
def test_installer_supports_external_package_and_temp_dirs(tmp_path):
    fake_python = tmp_path / "python"
    calls = tmp_path / "calls.log"
    site_packages = tmp_path / "site-packages"
    package_dir = tmp_path / "gpu-packages"
    temp_dir = tmp_path / "pip-tmp"
    site_packages.mkdir()
    fake_python.write_text(
        """#!/usr/bin/env bash
set -eu
printf '%s\\n' \"$*\" >> \"$CALL_LOG\"
if [[ \"$1\" == \"-c\" ]]; then
  printf '%s\\n' \"$FAKE_SITE_PACKAGES\"
elif [[ \"$1\" == \"-m\" && \"$2\" == \"pip\" ]]; then
  [[ -d \"$TMPDIR\" ]]
elif [[ \"$1\" == *\"scripts/check_gpu.py\" ]]; then
  exit 0
else
  echo \"unexpected python call: $*\" >&2
  exit 2
fi
""",
        encoding="utf-8",
    )
    fake_python.chmod(0o755)
    env = {
        **os.environ,
        "PYTHON": str(fake_python),
        "CALL_LOG": str(calls),
        "FAKE_SITE_PACKAGES": str(site_packages),
        "GPU_PACKAGE_DIR": str(package_dir),
        "PIP_TMPDIR": str(temp_dir),
    }
    subprocess.run(["bash", str(SCRIPT)], env=env, check=True, capture_output=True, text=True)
    pip_call = next(line for line in calls.read_text().splitlines() if line.startswith("-m pip install"))
    assert "--no-cache-dir" not in pip_call
    assert "--cache-dir" in pip_call
    assert "--retries 10" in pip_call
    assert "--timeout 300" in pip_call
    assert f"--target {package_dir}" in pip_call
    assert "numpy==2.1.3" in pip_call
    assert "fsspec==2024.9.0" in pip_call
    assert "pillow==11.3.0" in pip_call
    assert package_dir.is_dir()
    assert temp_dir.is_dir()
    assert (site_packages / "99-whisper-factory-gpu.pth").read_text().strip() == str(package_dir)
