"""A file-based model registry: every model version, its metrics, lineage and stage.

    artifacts/registry/registry.json   index of versions and stages
    artifacts/registry/v<N>.json       weights + metadata for one version

Stages: production (serving), archived (was production), rejected (failed the promotion gate).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional

from .model import ChurnModel


def fingerprint(rows) -> str:
    """Hash of the training data, so every model can be traced back to exactly what it learned from."""
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()[:12]


class Registry:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "registry.json"
        self.index: Dict[str, Any] = (json.loads(self.index_path.read_text()) if self.index_path.exists()
                                      else {"versions": {}, "production": None, "events": []})

    def _save(self):
        self.index_path.write_text(json.dumps(self.index, indent=2))

    def register(self, model: ChurnModel, metrics: Dict[str, float], meta: Dict[str, Any]) -> int:
        version = len(self.index["versions"]) + 1
        (self.root / f"v{version}.json").write_text(json.dumps({"model": model.to_dict(), "metrics": metrics, **meta}))
        self.index["versions"][str(version)] = {"stage": "registered", "metrics": metrics, **meta}
        self._save()
        return version

    def set_stage(self, version: int, stage: str, reason: str, week: int):
        if stage == "production":
            current = self.index["production"]
            if current is not None:
                self.index["versions"][str(current)]["stage"] = "archived"
            self.index["production"] = version
        self.index["versions"][str(version)]["stage"] = stage
        self.index["events"].append({"week": week, "version": version, "stage": stage, "reason": reason})
        self._save()

    def production(self) -> Optional[int]:
        return self.index["production"]

    def load(self, version: int) -> ChurnModel:
        return ChurnModel.from_dict(json.loads((self.root / f"v{version}.json").read_text())["model"])
