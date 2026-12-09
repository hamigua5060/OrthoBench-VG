#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把归档里的候选技能复制成"文件身份唯一"的版本。

问题：变异保留父技能的 skill_id，于是所有候选的评估记录都叫
`<split>-skill-textbook_v1-<cid>.jsonl`，迁移/诊断阶段（不带 run-tag）会撞名，
续跑逻辑会把别人的记录当成自己的。

做法：复制到 `<root>/<cid>/skill.json`，并把 skill_id 改成候选 id。只影响下游
（transfer/diagnose）的文件命名，不动进化阶段的任何记录。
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
