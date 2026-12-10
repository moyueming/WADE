

from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys
from pathlib import Path

LEGACY_PACKAGES = ("grade", "preference_aligned_rl_eda")


def project_path(root, relative):
    current = Path(root) / relative
    legacy_names = {
        "scripts/kreda_rl.py": "scripts/grade_rl.py",
        "scripts/kreda_baselines.py": "scripts/grade_baselines.py",
        "configs/kreda/galaxy.yaml": "configs/grade/galaxy.yaml",
    }
    legacy = Path(root) / legacy_names.get(relative, relative)
    return legacy if not current.exists() and legacy.is_file() else current


class _LegacyModuleAlias(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path=None, target=None):
        legacy = next((name for name in LEGACY_PACKAGES if fullname.startswith(name + ".")), None)
        if legacy is None:
            return None
        suffix = fullname[len(legacy) :]
        if legacy == "preference_aligned_rl_eda" and (suffix == ".grade" or suffix.startswith(".grade.")):
            suffix = ".rl" + suffix[len(".grade") :]
        module = importlib.import_module("kreda" + suffix)
        spec = importlib.util.spec_from_loader(
            fullname, self, is_package=hasattr(module, "__path__")
        )
        spec.loader_state = module
        return spec

    def create_module(self, spec):
        return spec.loader_state

    def exec_module(self, module):
        pass


def install_legacy_aliases():
    for legacy in LEGACY_PACKAGES:
        sys.modules[legacy] = sys.modules["kreda"]
    if not any(isinstance(finder, _LegacyModuleAlias) for finder in sys.meta_path):
        sys.meta_path.insert(0, _LegacyModuleAlias())
