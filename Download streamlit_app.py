"""Compatibility entry point for existing Streamlit deployments."""
import runpy
import sys
from pathlib import Path

online = Path(__file__).resolve().parent / "online"
if str(online) not in sys.path:
    sys.path.insert(0, str(online))
runpy.run_path(str(online / "streamlit_app.py"), run_name="__main__")
