"""Root Streamlit Community Cloud entrypoint for Radar Emendas."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from radar_emendas.dashboard.app import main  # noqa: E402

main()
