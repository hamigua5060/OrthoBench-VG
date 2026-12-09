#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Copy archived candidate skills into versions with unique file identities.

Problem: a mutation keeps the parent's skill_id, so the evaluation records of every candidate are named
`<split>-skill-textbook_v1-<cid>.jsonl`; in the transfer / diagnosis stages (no run-tag) the names would collide
and the resume logic would take another candidate's records for its own.

Fix: copy to `<root>/<cid>/skill.json` and set skill_id to the candidate id. This only changes file names downstream
(transfer / diagnose) and leaves every record of the evolution stage untouched.
"""

from __future__ import annotations

import json
from pathlib import Path


def normalized_skill_copy(src: Path, out_root: Path, cid: str) -> Path:
    skill = json.loads(Path(src).read_text(encoding="utf-8"))
    skill["skill_id"] = cid
    dst = Path(out_root) / cid / "skill.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(skill, ensure_ascii=False, indent=2), encoding="utf-8")
    return dst
