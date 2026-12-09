#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Path constants for the public OrthoBench-VG release (self-contained)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CODE = ROOT / "code"

# Derived annotations live in derived/; source images are not redistributed.
DATA = ROOT / "derived"
LITE = DATA
SUBSETS = DATA / "subsets"
DERIVED = DATA
LEGACY_DATA = ROOT / "build"  # output of the data-build scripts (see README)

# Per-item model outputs, one directory per column.
RUNS = ROOT / "records"
NEW_RUNS = ROOT / "records"

# Skill-search (DGM) and local-model skill-transfer artefacts.
EXPERIMENTS = ROOT / "experiments"
DGM = EXPERIMENTS / "dgm-skill"
STATS = DATA / "stats"
LOCAL = EXPERIMENTS / "local-dgm"
LEGACY_RUNS = ROOT / "records"
LOGS = DATA / "logs"

# Figures.
FIGURES = ROOT / "figures"
MAIN_FIGS = FIGURES
INTERMEDIATE_FIGS = FIGURES / "generated"
FIG7 = FIGURES / "fig7"

DOCS = ROOT / "docs"
MANUSCRIPT_DIR = DOCS / "manuscript"
MANUSCRIPT = MANUSCRIPT_DIR / "OrthoBench-VG_Manuscript.tex"
SI = MANUSCRIPT_DIR / "OrthoBench-VG_Supplementary_Information.tex"
REPORTS = DOCS / "reports"
PROTOCOLS = DOCS / "protocols"

RELEASE = ROOT
