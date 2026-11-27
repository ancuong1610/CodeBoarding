import argparse
import logging
import os
import shutil
import sys
from contextlib import chdir
from dataclasses import replace
from pathlib import Path

from tqdm import tqdm

from agents.llm_config import LLMConfigError
from agents.llm_errors import LLMAuthError, LLMQuotaError
from diagram_analysis.exceptions import ScopeSemanticsError
from codeboarding_cli.bootstrap import bootstrap_environment, resolve_local_run_paths, resolve_user_config_path
from codeboarding_cli.view_instructions import print_view_instructions
from codeboarding_workflows.analysis import run_full
from codeboarding_workflows.orchestration import run_analysis_pipeline
from codeboarding_workflows.sources import SourceContext, local_source, remote_source
from infra.constants import CLI_ROOT_DOCUMENT_NAME
from diagram_analysis import DEFAULT_DEPTH_CAP, RunContext, RunPaths
from infra.monitoring import monitor_execution
from infra.monitoring.paths import get_monitoring_run_dir
from output_generators.rendering import render_docs
from infra.repo_utils import get_branch, store_token
from infra.repo_utils.git_ops import get_current_commit
from infra.repo_utils.ignore import initialize_codeboardingignore
from infra.tool_registry.paths import embedded_node_path, get_servers_dir
from infra.utils import ANALYSIS_FILENAME, CODEBOARDING_DIR_NAME, copy_files, monitoring_enabled

logger = logging.getLogger(__name__)


def add_arguments(subparsers: argparse._SubParsersAction, parents: list[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser(
        "full",
        parents=parents,
        help="Run a full analysis on a local repository or one or more remote URLs.",
    )
    parser.add_argument(
        "repositories",
        nargs="*",
        help="One or more Git repository URLs to generate documentation for (remote mode)",
    )
    parser.add_argument(
        "--upload",
        action="store_true",
        help="Upload onboarding materials to GeneratedOnBoardings repo (remote only)",
    )
    parser.add_argument(
        "--safe-static",
        action="store_true",
        help=(
            "Analyze local Python, JavaScript, and TypeScript without project build tools or pickle caches. "
            "Requires installed tools and a private external output directory."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force full reanalysis, skipping cached static analysis",
    )
    parser.add_argument(
        "--depth-cap",
        dest="depth_cap",
        type=int,
        default=DEFAULT_DEPTH_CAP,
        help=(
            "Maximum allowed hierarchy depth for automatic expansion (default: "
            f"{DEFAULT_DEPTH_CAP}). A component that outgrows the leaf ceiling is flagged expandable "
            "regardless and can be expanded on demand; raise this only to auto-expand deeper up front. "
            "This configures metadata.depth_cap, "
            "not metadata.depth_level (the depth actually reached)."
        ),
    )


def validate_arguments(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    has_remote_repos = bool(args.repositories)
    has_local_repo = args.local is not None

    if args.safe_static:
        if not has_local_repo:
            parser.error("--safe-static requires --local")
        if not args.output_dir or args.output_dir.resolve().is_relative_to(args.local.resolve()):
            parser.error("--safe-static requires --output-dir outside the repository")
        if args.binary_location is not None:
            parser.error("--safe-static uses the engine's installed tools and cannot use --binary-location")

    if has_remote_repos == has_local_repo:
        parser.error("Provide either one or more remote repositories or --local, but not both.")
    elif not has_local_repo:
        if args.render is not None:
            parser.error("--render only works with --local")
        if args.output_dir:
            parser.error("--output-dir only works with --local")
        if args.project_name:
            parser.error("--project-name only works with --local")
    else:
        if not args.local.is_dir():
            parser.error(f"Local repository path is not an existing directory: {args.local}")
        if args.upload:
            parser.error("--upload only works with remote repositories")


def run_from_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    validate_arguments(args, parser)

    if args.local is None:
        _run_remote(args)
        return
    if args.safe_static:
        paths = resolve_local_run_paths(args)
        servers_dir = get_servers_dir()
        node_paths = (os.getenv("CODEBOARDING_NODE_PATH"), embedded_node_path(servers_dir), shutil.which("node"))
        trusted_paths = [Path.home(), servers_dir, Path(sys.executable), Path(sys.base_prefix)]
        trusted_paths.extend(Path(path) for path in node_paths if path)
        if not args.no_llm:
            trusted_paths.append(resolve_user_config_path())
        if any(path.resolve().is_relative_to(paths.repo_path) for path in trusted_paths):
            parser.error("--safe-static requires HOME, installed tools and user config outside the repository")
        paths.output_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        output_stat = paths.output_dir.stat()
        if os.name == "posix" and (output_stat.st_uid != os.getuid() or output_stat.st_mode & 0o077):
            parser.error("--safe-static requires an output directory owned by you with mode 0700")
        # Provider model metadata is cached relative to cwd.
        with chdir(paths.output_dir):
            _run_local(args, paths)
        return
    _run_local(args)


def _run_local(args: argparse.Namespace, run_paths: RunPaths | None = None) -> None:
    run_paths = run_paths or resolve_local_run_paths(args)

    try:
        bootstrap_environment(run_paths.output_dir, args.binary_location, args.no_llm, safe_static=args.safe_static)
    except LLMConfigError as exc:
        logger.error("LLM provider not configured: %s", exc)
        raise SystemExit(1) from exc
    logger.info("Starting CodeBoarding documentation generation...")

    should_monitor = args.enable_monitoring or monitoring_enabled()
    run_paths.output_dir.mkdir(parents=True, exist_ok=True)
    initialize_codeboardingignore(run_paths.output_dir)

    def scope(src: SourceContext, run_context: RunContext) -> None:
        if args.safe_static and should_monitor:
            run_context = replace(run_context, log_path=str(run_paths.output_dir / "monitoring" / run_context.run_id))
        run_full(
            RunPaths(repo_path=src.repo_path, output_dir=src.artifact_dir, project_name=src.project_name),
            run_context,
            depth_cap=args.depth_cap,
            monitoring_enabled=should_monitor,
            force_full=args.force or args.safe_static,
            source_sha=None if args.safe_static else get_current_commit(src.repo_path),
            no_llm=args.no_llm,
            safe_static=args.safe_static,
        )

    run_analysis_pipeline(
        source=local_source(
            repo_path=run_paths.repo_path,
            project_name=run_paths.project_name,
            artifact_dir=run_paths.output_dir,
        ),
        scope=scope,
    )
    logger.info(f"Analysis generated successfully in {run_paths.output_dir}")

    print_view_instructions(run_paths.output_dir / ANALYSIS_FILENAME)


def _run_remote(args: argparse.Namespace) -> None:
    output_dir = Path.cwd() / CODEBOARDING_DIR_NAME
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        bootstrap_environment(output_dir, args.binary_location, args.no_llm)
    except LLMConfigError as exc:
        logger.error("LLM provider not configured: %s", exc)
        raise SystemExit(1) from exc
    logger.info("Starting CodeBoarding documentation generation...")

    if not args.repositories:
        logger.error("No repositories specified")
        return

    should_monitor = args.enable_monitoring or monitoring_enabled()

    if args.upload:
        try:
            store_token()
        except Exception as exc:
            logger.warning(f"Could not store GitHub token: {exc}")

    workspace_root = Path.cwd()

    for repo_url in tqdm(args.repositories, desc="Generating docs for repos"):
        try:
            _process_one_remote(
                repo_url=repo_url,
                workspace_root=workspace_root,
                depth_cap=args.depth_cap,
                upload=args.upload,
                should_monitor=should_monitor,
                no_llm=args.no_llm,
            )
        except (LLMAuthError, LLMQuotaError, ScopeSemanticsError):
            # The next repository would fail the same way, so stop the run.
            raise
        except Exception:
            logger.exception("Failed to process repository %s", repo_url)
            continue

    logger.info("All repositories processed successfully!")


def _process_one_remote(
    repo_url: str,
    workspace_root: Path,
    depth_cap: int,
    upload: bool,
    should_monitor: bool,
    no_llm: bool,
) -> None:
    def scope(src: SourceContext, run_context: RunContext) -> None:
        repo_output_dir = workspace_root / src.project_name / CODEBOARDING_DIR_NAME
        repo_output_dir.mkdir(parents=True, exist_ok=True)
        initialize_codeboardingignore(repo_output_dir)

        monitoring_dir = get_monitoring_run_dir(run_context.log_path, create=should_monitor)
        with monitor_execution(
            run_id=run_context.run_id,
            output_dir=str(monitoring_dir),
            enabled=should_monitor,
        ) as mon:
            mon.step(f"processing_{src.project_name}")
            analysis_path = run_full(
                RunPaths(repo_path=src.repo_path, output_dir=src.artifact_dir, project_name=src.project_name),
                run_context,
                depth_cap=depth_cap,
                monitoring_enabled=should_monitor,
                source_sha=get_current_commit(src.repo_path),
                no_llm=no_llm,
            )
            render_docs(
                analysis_path=analysis_path,
                repo_name=src.project_name,
                repo_ref=f"{repo_url}/blob/{get_branch(src.repo_path)}/",
                temp_dir=src.artifact_dir,
                format=".md",
                root_name=CLI_ROOT_DOCUMENT_NAME,
                demo_mode=True,
            )

            artifacts = [*src.artifact_dir.glob("*.md"), *src.artifact_dir.glob("*.json")]
            if artifacts:
                copy_files(artifacts, repo_output_dir)
            else:
                logger.warning("No markdown or JSON files found in %s", src.artifact_dir)

    run_analysis_pipeline(
        source=remote_source(repo_url, upload=upload),
        scope=scope,
    )
