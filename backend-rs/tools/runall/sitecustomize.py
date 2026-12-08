"""Test hook for the Python reference backend (parity harness only).

With this directory on PYTHONPATH and CHAINNER_RUN_ALL_NODES=1, every node counts
as having side effects, so nodes nobody consumes still run and broadcast.
"""

import builtins
import os
import sys

if os.environ.get("CHAINNER_RUN_ALL_NODES") == "1":
    _orig_import = builtins.__import__

    def _import(name, *args, **kwargs):
        module = _orig_import(name, *args, **kwargs)
        cc = sys.modules.get("chain.chain")
        if cc is not None and hasattr(cc, "FunctionNode") and not getattr(cc, "_run_all_patched", False):
            cc._run_all_patched = True
            cc.FunctionNode.has_side_effects = lambda self: True
        return module

    builtins.__import__ = _import


if os.environ.get("CHAINNER_TEST_NO_DROPOUT") == "1":
    # MAT calls F.dropout(training=True) at inference; keep everything so runs are deterministic
    _orig_import2 = builtins.__import__

    def _import2(name, *args, **kwargs):
        module = _orig_import2(name, *args, **kwargs)
        f = sys.modules.get("torch.nn.functional")
        if f is not None and not getattr(f, "_no_dropout_patched", False):
            f._no_dropout_patched = True
            f.dropout = lambda input, p=0.5, training=True, inplace=False: input / (1 - p) if training else input
        return module

    builtins.__import__ = _import2
