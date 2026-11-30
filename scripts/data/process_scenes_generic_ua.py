#!/usr/bin/env python
"""``process_scenes.py`` with a generic HTTP User-Agent (no project or repository name), for large census runs.

The MegaScenes bucket needs no identification; this keeps project details out of outside requests. Same arguments
as ``process_scenes.py``:

    .venv/bin/python scripts/data/process_scenes_generic_ua.py --top 5000 --workers 16
"""
import runpy
import sys
from pathlib import Path

import timemachine.megascenes.s3 as s3

s3.USER_AGENT = "research-data-client/0.1"
sys.argv[0] = str(Path(__file__).with_name("process_scenes.py"))
runpy.run_path(sys.argv[0], run_name="__main__")
