#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Entrenamiento definitivo de pointnettransformer. Toda la lógica está en dental_cli.py / dental_engine.py (compartida por los 4 modelos)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dental_cli import run  # noqa: E402

if __name__ == "__main__":
    run("pointnettransformer")
