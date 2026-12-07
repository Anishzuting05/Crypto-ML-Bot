import os
import sys
import time
import socket
import subprocess
from pathlib import Path

# Required for PyInstaller multiprocessing on Windows
if getattr(sys, "frozen", False):
    import multiprocessing
    multiprocessing.freeze_support()


def _ensure_stdio():
    """Ensure stdout/stderr exist in PyInstaller --windowed builds."""
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")


def _get_dashboard_path() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS) / "demo_dashboard.py"
    return Path(__file__).parent / "demo_dashboard.py"


def _run_streamlit_worker():
    """Entry point when launched as the dedicated Streamlit subprocess."""
    _ensure_stdio()
    import streamlit.web.cli as stcli

    dashboard_path = _get_dashboard_path()
    sys.argv = [
        "streamlit",
        "run",
        str(dashboard_path),
        "--server.port=8501",
        "--server.address=127.0.0.1",
        "--server.headless=true",
        "--browser.gatherUsageStats=false",
        "--server.runOnSave=false",
        "--global.developmentMode=false",
    ]
    sys.exit(stcli.main())


def run_streamlit() -> subprocess.Popen:
    """Runs the Streamlit app in a separate OS process."""
    if getattr(sys, "frozen", False):
        cmd = [sys.executable, "--streamlit-worker"]
    else:
        dashboard_path = _get_dashboard_path()
        cmd = [
            sys.executable,
            "-m", "streamlit",
            "run", str(dashboard_path),
            "--server.port=8501",
            "--server.address=127.0.0.1",
            "--server.headless=true",
            "--browser.gatherUsageStats=false",
            "--server.runOnSave=false",
        ]

    creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    return subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=creationflags,
    )


def _wait_for_server(port: int = 8501, timeout: float = 25.0, proc: subprocess.Popen | None = None) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return True
        except OSError:
            time.sleep(0.25)
    return False


def main():
    _ensure_stdio()
    import webview

    print("Starting Crypto ML Bot Dashboard...")
    streamlit_process = run_streamlit()

    print("Waiting for Streamlit server to start...")
    if not _wait_for_server(port=8501, timeout=25.0, proc=streamlit_process):
        print("Failed to start Streamlit server on http://127.0.0.1:8501")
        if streamlit_process.poll() is None:
            streamlit_process.terminate()
        sys.exit(1)

    window = webview.create_window(
        title="Crypto ML Bot | Live Demo",
        url="http://127.0.0.1:8501",
        width=1200,
        height=800,
        resizable=True,
        fullscreen=False,
        background_color="#0e1117",
    )

    try:
        webview.start(debug=False)
    finally:
        print("Closing dashboard and stopping Streamlit server...")
        if streamlit_process.poll() is None:
            streamlit_process.terminate()
            try:
                streamlit_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                streamlit_process.kill()


if __name__ == "__main__":
    if "--streamlit-worker" in sys.argv:
        _run_streamlit_worker()
    else:
        main()
