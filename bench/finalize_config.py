#!/usr/bin/env python3
"""收尾：把生产配置改回最终形态（撤销调试包装、保留链式 MTP），并打印 diff 供核对。

  exe: /home/cloud/Strata/tools/strata-trace.sh  →  /home/cloud/Strata/build/strata
  其余参数（--mtp --spec 4 --batch-mtp --layer-split 24 --batch 4 --batch-groups 2 ...）保持不变。
"""
import json
import shutil
from pathlib import Path

CFG = Path("/home/cloud/Strata/strata-iq3_xxs.json")
FINAL_EXE = "/home/cloud/Strata/build/strata"

cfg = json.loads(CFG.read_text())
before = cfg.get("exe")
cfg["exe"] = FINAL_EXE
shutil.copy(CFG, CFG.with_suffix(".json.bak-before-finalize"))     # 原样留档
CFG.write_text(json.dumps(cfg, indent=1))
print(f"exe: {before}  ->  {cfg['exe']}")
print("args:", " ".join(a for a in cfg["args"] if a.startswith("--")))
