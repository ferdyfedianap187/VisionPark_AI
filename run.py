
import os
import sys
import subprocess
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
APP_PATH = ROOT_DIR / "app" / "main.py"

if __name__ == "__main__":
    os.chdir(ROOT_DIR)

    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT_DIR) + os.pathsep + env.get(
        "PYTHONPATH", ""
    )

    subprocess.run(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(APP_PATH),
        ],
        cwd=str(ROOT_DIR),
        env=env,
    )
