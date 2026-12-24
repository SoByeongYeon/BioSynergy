#!/usr/bin/env python3
"""Compatibility entrypoint; prefer ``analysis/run.py run synergy_dynamic_interaction``."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from biosynergy.task.analysis.run import compat_main
if __name__ == "__main__":
    compat_main("synergy_dynamic_interaction")
