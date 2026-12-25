"""python -m stage6.dashboard [--port 8501]   Starts the dashboard with its own dark theme (config in stage6/dashboard/.streamlit)."""
import subprocess, sys
from pathlib import Path

def main():
    here = Path(__file__).resolve().parent
    port = sys.argv[sys.argv.index("--port") + 1] if "--port" in sys.argv else "8501"
    cmd = [sys.executable, "-m", "streamlit", "run", str(here / "app.py"), "--server.port", port]
    raise SystemExit(subprocess.call(cmd, cwd=str(here)))     # cwd = dashboard folder so that its .streamlit/config.toml (theme) is used

if __name__ == "__main__":
    main()
