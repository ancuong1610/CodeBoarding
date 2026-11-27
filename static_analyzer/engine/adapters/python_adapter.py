"""Python language adapter using Pyright."""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from pathlib import Path

from infra.repo_utils.ignore import RepoIgnoreManager
from static_analyzer.config import Language
from static_analyzer.engine.language_adapter import LanguageAdapter


class PythonAdapter(LanguageAdapter):
    def __init__(self, safe_static: bool = False) -> None:
        self._safe_static = safe_static

    @property
    def language(self) -> str:
        return "Python"

    @property
    def language_enum(self) -> Language:
        return Language.PYTHON

    @property
    def lsp_command(self) -> list[str]:
        return ["pyright-langserver", "--stdio"]

    @property
    def language_id(self) -> str:
        return "python"

    def get_lsp_env(self, project_root: Path | None = None, source_files: Sequence[Path] = ()) -> dict[str, str]:
        if self._safe_static:
            search_paths = [str(Path(sys.executable).parent), os.environ.get("PATH", "")]
            return {
                "PATH": os.pathsep.join(path for path in search_paths if path),
                "PYTHONSAFEPATH": "1",
                "PYTHONNOUSERSITE": "1",
                "PYTHONPATH": "",
                "PYTHONHOME": "",
            }
        return {}

    def get_lsp_init_options(self, ignore_manager: RepoIgnoreManager | None = None) -> dict:
        return {
            "python": {
                "analysis": {
                    "autoSearchPaths": True,
                    "diagnosticMode": "workspace",
                    "useLibraryCodeForTypes": True,
                },
            },
        }

    def get_workspace_settings(self) -> dict | None:
        # All six rules default to "none" under basic mode.  Raising them to
        # "warning" makes pyright include the diagnostic code (e.g.
        # reportUnusedImport) which is needed for dead-code categorization.
        interpreter = {"pythonPath": sys.executable} if self._safe_static else {}
        return {
            "python": {
                **interpreter,
                "analysis": {
                    "typeCheckingMode": "basic",
                    "diagnosticSeverityOverrides": {
                        "reportUnusedImport": "warning",
                        "reportUnusedVariable": "warning",
                        "reportUnusedFunction": "warning",
                        "reportUnusedClass": "warning",
                        "reportUnusedParameter": "warning",
                        "reportUnreachable": "warning",
                    },
                },
            },
        }
