#!/usr/bin/env python3
import shutil
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, "/home/cloud")

from apps.workspace.sandbox import DEFAULT_SANDBOX, SandboxManager, write_project_files

tmp = Path(tempfile.mkdtemp(prefix="sandbox-test-"))
try:
    sb_cfg = dict(DEFAULT_SANDBOX, root=str(tmp / "sb_run"))
    mgr = SandboxManager(
        get_lab_cfg=lambda: {"python": "/usr/bin/python3", "dirname": "lab", "gpu": "2"},
        get_ws_dir=lambda uid: tmp / "ws" / uid,
        resolve_ws_path=lambda uid, rel: tmp / "ws" / uid / rel,
        sandbox_cfg=sb_cfg,
    )
    # 1. Python execution test
    r1 = mgr.run_code("u-test", "python", "print(17 * 23)")
    assert r1["exit"] == 0 and "391" in r1["stdout"], r1
    # 2. C++17 compile & run test
    r2 = mgr.run_code("u-test", "cpp", '#include <iostream>\nint main(){std::cout<<13*19<<std::endl;}')
    assert r2["exit"] == 0 and "247" in r2["stdout"], r2
    # 3. Path traversal guard
    try:
        write_project_files(tmp, {"../escape.txt": "bad"})
        assert False, "expected ValueError"
    except ValueError:
        pass
    print("ALL SANDBOX MANAGER TESTS PASSED")
finally:
    shutil.rmtree(tmp, ignore_errors=True)
