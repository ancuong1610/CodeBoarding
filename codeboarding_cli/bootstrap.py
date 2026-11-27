import argparse
import logging
import os
from pathlib import Path

from agents.llm_config import configure_models, validate_api_key_provided
from health.plugins import get_registries, load_plugins
from diagram_analysis.run_context import RunPaths
from infra.install import enable_on_demand_install, ensure_tools
from infra.logging_config import setup_logging
from infra.user_config import CONFIG_PATH, ensure_config_template, load_user_config
from infra.utils import CODEBOARDING_DIR_NAME
from infra.vscode_constants import update_config

logger = logging.getLogger(__name__)


def resolve_local_run_paths(args: argparse.Namespace) -> RunPaths:
    """Derive the paths + project name shared by all local-mode commands.

    Pure: no I/O, no mkdir. Callers decide when to create the output directory,
    since ``bootstrap_environment`` vs ``mkdir`` ordering differs by command.
    """
    repo_path = args.local.resolve()
    output_dir = args.output_dir.resolve() if args.output_dir else repo_path / CODEBOARDING_DIR_NAME
    project_name = args.project_name or repo_path.name
    return RunPaths(repo_path=repo_path, output_dir=output_dir, project_name=project_name)


def resolve_user_config_path() -> Path:
    """Return the configured absolute TOML path or the standard user config."""
    override = os.getenv("CODEBOARDING_CONFIG_PATH")
    path = Path(override) if override else CONFIG_PATH
    if not path.is_absolute():
        raise ValueError("CODEBOARDING_CONFIG_PATH must be an absolute path")
    return path


def bootstrap_environment(
    output_dir: Path, binary_location: Path | None, no_llm: bool = False, safe_static: bool = False
) -> None:
    setup_logging(log_dir=output_dir)
    # Why: with no_llm the user config is provider and model settings only; reading it could only mislead.
    if not no_llm:
        config_path = resolve_user_config_path()
        if not safe_static and not os.getenv("CODEBOARDING_CONFIG_PATH"):
            ensure_config_template(config_path)
        user_cfg = load_user_config(config_path)
        user_cfg.apply_to_env()
        configure_models(agent_model=user_cfg.llm.agent_model)
        validate_api_key_provided()
    if safe_static:
        return
    load_plugins(get_registries())
    if binary_location is not None:
        update_config(binary_location)
    else:
        # Why: ensure_tools() already short-circuits via needs_install() and also
        # repairs a deleted ~/.codeboarding/servers/nodeenv/ independently of the
        # fingerprint check. Pre-gating with needs_install() here would skip that
        # repair when binaries look current but the runtime directory was deleted.
        # Only the base tools here: the analysis installs its languages' servers once it has found them.
        ensure_tools(auto_install_npm=True, auto_install_vcpp=True, languages=())
        enable_on_demand_install(auto_install_npm=True, auto_install_vcpp=True)
