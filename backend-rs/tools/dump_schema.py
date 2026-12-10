"""
Extract every node schema, category and package of the Python backend as JSON.

The Rust backend embeds these files, so the front-end sees exactly the same
nodes, inputs, outputs and Navi types. Libraries that aren't installed (torch,
onnx, ncnn, ...) are replaced by stubs; only the schemas are read, nothing runs.

usage: python dump_schema.py <backend/src of a `main` branch checkout> <out dir>
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import json
import sys
import types
from pathlib import Path

src, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
sys.path.insert(0, str(src))

STUBBED = {
    "torch", "torchvision", "spandrel", "spandrel_extra_arches", "onnx", "onnxruntime",
    "onnxoptimizer", "ncnn", "ncnn_vulkan", "tensorrt", "facexlib", "einops", "pynvml",
    "google", "cuda", "pycuda", "polygraphy", "safetensors",
}


class _Meta(type):
    def __getattr__(cls, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _make(f"{cls.__name__}.{name}")

    def __getitem__(cls, item):
        return cls

    def __or__(cls, other):
        return cls

    def __ror__(cls, other):
        return cls

    def __call__(cls, *args, **kwargs):
        # decorators (e.g. @torch.inference_mode()) must hand the function back
        if len(args) == 1 and callable(args[0]) and not kwargs and not isinstance(args[0], _Meta):
            return args[0]
        return _Value()

    def __iter__(cls):
        return iter(())


class _Value:
    """What a stubbed call returns: behaves like 0 / "" / [] / False."""

    def __getattr__(self, n):
        if n.startswith("__") and n.endswith("__"):
            raise AttributeError(n)
        return _Value()

    def __call__(self, *a, **k):
        return _Value()

    def __index__(self):
        return 0

    __int__ = __index__

    def __float__(self):
        return 0.0

    def __str__(self):
        return ""

    def __bool__(self):
        return False

    def __len__(self):
        return 0

    def __iter__(self):
        return iter(())

    def __getitem__(self, k):
        return _Value()

    def __contains__(self, k):
        return False

    def __eq__(self, o):
        return isinstance(o, _Value)

    def __hash__(self):
        return 0

    def __lt__(self, o):
        return False

    __gt__ = __le__ = __ge__ = __lt__


def _make(name: str):
    return _Meta(name, (object,), {"__getattr__": lambda self, n: _Value(), "__call__": lambda self, *a, **k: _Value()})


class _StubModule(types.ModuleType):
    __path__: list[str] = []

    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _make(f"{self.__name__}.{name}")


class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in STUBBED:
            try:
                if importlib.machinery.PathFinder.find_spec(fullname.split(".")[0]) is not None:
                    return None  # really installed
            except Exception:
                pass
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        return _StubModule(spec.name)

    def exec_module(self, module):
        pass


sys.meta_path.insert(0, _Finder())

import api  # noqa: E402
from api import Group  # noqa: E402

for pkg in ["standard", "pytorch", "ncnn", "onnx", "tensorrt", "external"]:
    importlib.import_module(f"packages.chaiNNer_{pkg}")
errors = api.registry.load_nodes(str(src / "server.py"))
for e in errors:
    print(f"load error: {e.module}: {e.error!r}", file=sys.stderr)

nodes = []
for node, sub in api.registry.nodes.values():
    nodes.append(
        {
            "schemaId": node.schema_id,
            "name": node.name,
            "category": sub.category.id,
            "nodeGroup": sub.id,
            "inputs": [x.to_dict() for x in node.inputs],
            "outputs": [x.to_dict() for x in node.outputs],
            "groupLayout": [g.to_dict() if isinstance(g, Group) else g for g in node.group_layout],
            "iteratorInputs": [x.to_dict() for x in node.iterable_inputs],
            "iteratorOutputs": [x.to_dict() for x in node.iterable_outputs],
            "keyInfo": node.key_info.to_dict() if node.key_info else None,
            "suggestions": [x.to_dict() for x in node.suggestions],
            "description": node.description,
            "seeAlso": node.see_also,
            "icon": node.icon,
            "kind": node.kind,
            "hasSideEffects": node.side_effects,
            "deprecated": node.deprecated,
            "features": node.features,
            # not part of /nodes; the server strips it
            "_package": api.registry.get_package(node.schema_id).id,
            "_lazy": [i.id for i in node.inputs if getattr(i, "lazy", False)],
            # image outputs that are NOT clipped to 0..1 by ImageOutput.enforce
            "_unclipped": [o.id for o in node.outputs if getattr(o, "assume_normalized", True) is True],
            # image outputs with a fixed channel count that ImageOutput.enforce checks
            "_channels": {str(o.id): o.channels for o in node.outputs if getattr(o, "channels", None) is not None},
        }
    )

out.mkdir(parents=True, exist_ok=True)
(out / "nodes.json").write_text(
    json.dumps({"nodes": nodes, "categories": [c.to_dict() for c in api.registry.categories]}, indent=1)
)
packages = []
for package in api.registry.packages.values():
    d = package.to_dict()
    packages.append(d)
(out / "packages.json").write_text(json.dumps(packages, indent=1, default=str))
print(f"{len(nodes)} nodes, {len(packages)} packages, {len(errors)} load errors")
