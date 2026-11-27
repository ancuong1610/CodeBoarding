import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from codeboarding_cli.bootstrap import bootstrap_environment
from codeboarding_cli.main import main
from infra.tool_registry.paths import external_command
from static_analyzer import EngineConfig, StaticAnalyzer, get_static_analysis
from static_analyzer.engine.adapters.python_adapter import PythonAdapter
from static_analyzer.engine.adapters.typescript_adapter import TypeScriptAdapter


@pytest.mark.parametrize("destination", [None, ".codeboarding", "symlink"])
def test_safe_static_requires_output_outside_repository(tmp_path, destination, capsys):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".codeboarding").mkdir()
    (tmp_path / "symlink").symlink_to(repo / ".codeboarding")
    extra = []
    if destination:
        extra = ["--output-dir", str(tmp_path / "symlink" if destination == "symlink" else repo / destination)]
    with pytest.raises(SystemExit) as exc:
        main(["full", "--safe-static", "--no-llm", "--local", str(repo), *extra])
    assert exc.value.code == 2
    assert "--safe-static requires --output-dir outside the repository" in capsys.readouterr().err


def test_safe_static_dispatches_with_cache_reuse_disabled(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    stage = tmp_path / "stage"
    with (
        patch("codeboarding_cli.commands.full_analysis.bootstrap_environment"),
        patch("codeboarding_cli.commands.full_analysis.get_current_commit") as get_current_commit,
        patch("codeboarding_workflows.orchestration.RunContext.resolve"),
        patch("codeboarding_cli.commands.full_analysis.run_full") as run_full,
    ):
        main(["full", "--safe-static", "--no-llm", "--local", str(repo), "--output-dir", str(stage)])

    assert run_full.call_args.kwargs["safe_static"] is True
    assert run_full.call_args.kwargs["force_full"] is True
    assert run_full.call_args.args[0].output_dir == stage.resolve()
    get_current_commit.assert_not_called()


def test_safe_static_never_reads_pickle_or_installs_workspace_dependencies(tmp_path):
    with (
        patch("static_analyzer.install_workspace_dependencies") as install,
        patch("static_analyzer.StaticAnalyzer.start_clients", autospec=True, side_effect=_start_clients),
        patch("static_analyzer.StaticAnalyzer._run_full_lsp_pass") as analyze,
        patch("static_analyzer.StaticAnalysisCache.load_with_sha") as load_cache,
        patch("static_analyzer.ProjectScanner.scan", return_value=[]),
        patch("static_analyzer.ensure_language_servers"),
    ):
        get_static_analysis(tmp_path, cache_dir=tmp_path / "staging", safe_static=True)
    analyze.assert_called_once()
    load_cache.assert_not_called()
    install.assert_not_called()


def _start_clients(analyzer):
    analyzer._clients_started = True


@pytest.mark.parametrize("language", ["rust", "java", "kotlin", "go", "csharp", "dart", "cpp", "php"])
def test_safe_static_never_loads_unapproved_adapter(tmp_path, language):
    with (
        patch("static_analyzer.ProjectScanner.scan"),
        patch("static_analyzer._adapter_names_for", return_value=[language]),
        patch("static_analyzer.ensure_language_servers"),
        patch("static_analyzer.get_adapter") as get_adapter,
    ):
        with pytest.raises(RuntimeError, match="requires TypeScript, JavaScript, or Python"):
            StaticAnalyzer(tmp_path, safe_static=True)
    get_adapter.assert_not_called()


def test_safe_typescript_uses_pinned_server_and_no_typings_or_plugins(tmp_path, monkeypatch):
    trusted_server = tmp_path / "node_modules" / "typescript" / "lib" / "tsserver.js"
    trusted_server.parent.mkdir(parents=True)
    trusted_server.touch()
    monkeypatch.setattr("static_analyzer.engine.adapters.typescript_adapter.get_servers_dir", lambda: tmp_path)
    adapter = TypeScriptAdapter(safe_static=True)
    options = adapter.get_lsp_init_options()
    assert options["tsserver"]["path"] == str(trusted_server)
    assert options["disableAutomaticTypingAcquisition"] is True
    assert not options.get("plugins")
    assert adapter.get_lsp_commands(tmp_path) == []


def test_bootstrap_uses_explicit_user_config(tmp_path, monkeypatch):
    config = tmp_path / "trusted.toml"
    config.write_text('[provider]\nopenai_api_key = "test-key"\n', encoding="utf-8")
    monkeypatch.setenv("CODEBOARDING_CONFIG_PATH", str(config))
    monkeypatch.setenv("OPENAI_API_KEY", "")
    with (
        patch("codeboarding_cli.bootstrap.configure_models"),
        patch("codeboarding_cli.bootstrap.validate_api_key_provided"),
        patch("codeboarding_cli.bootstrap.load_plugins"),
        patch("codeboarding_cli.bootstrap.update_config"),
    ):
        bootstrap_environment(tmp_path, binary_location=tmp_path)
    assert os.environ["OPENAI_API_KEY"] == "test-key"


def test_safe_python_isolates_interpreter_probe():
    adapter = PythonAdapter(safe_static=True)
    assert adapter.get_workspace_settings()["python"]["pythonPath"] == sys.executable
    child_env = adapter.get_lsp_env()
    assert child_env.pop("PATH").split(os.pathsep)[0] == str(Path(sys.executable).parent)
    assert child_env == {"PYTHONSAFEPATH": "1", "PYTHONNOUSERSITE": "1", "PYTHONPATH": "", "PYTHONHOME": ""}


def test_safe_bootstrap_uses_existing_tools(tmp_path):
    with (
        patch("codeboarding_cli.bootstrap.load_plugins") as plugins,
        patch("codeboarding_cli.bootstrap.ensure_tools") as ensure_tools,
        patch("codeboarding_cli.bootstrap.enable_on_demand_install") as on_demand,
    ):
        bootstrap_environment(tmp_path, binary_location=None, no_llm=True, safe_static=True)
    plugins.assert_not_called()
    ensure_tools.assert_not_called()
    on_demand.assert_not_called()


def test_safe_static_rejects_user_config_symlink_into_repository(tmp_path, monkeypatch, capsys):
    repo = tmp_path / "repo"
    repo.mkdir()
    config = tmp_path / "config.toml"
    config.symlink_to(repo / "config.toml")
    monkeypatch.setenv("CODEBOARDING_CONFIG_PATH", str(config))

    with pytest.raises(SystemExit) as exc:
        main(["full", "--safe-static", "--local", str(repo), "--output-dir", str(tmp_path / "stage")])

    assert exc.value.code == 2
    assert "installed tools and user config outside the repository" in capsys.readouterr().err


def test_external_command_rejects_a_launcher_symlink_into_repository(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    target = repo / "tool"
    target.touch(mode=0o700)
    launcher = tmp_path / "launcher"
    launcher.symlink_to(target)

    with pytest.raises(RuntimeError, match="inside|installed in the analyzed repository"):
        external_command([str(launcher), "--stdio"], repo)


def test_safe_static_does_not_prepare_an_allowlisted_project(tmp_path):
    with patch("static_analyzer.ProjectScanner.scan", return_value=[]):
        analyzer = StaticAnalyzer(tmp_path, safe_static=True)
    adapter = PythonAdapter(safe_static=True)
    config = EngineConfig(adapter, tmp_path)
    with (
        patch.object(adapter, "prepare_project") as prepare,
        patch.object(adapter, "get_lsp_command", return_value=[sys.executable]),
        patch.object(adapter, "lift_import_filters") as lift_import_filters,
        patch.object(analyzer, "_start_engine_client") as start_client,
    ):
        analyzer._spawn_engine_client(config)

    start_client.assert_called_once()
    prepare.assert_not_called()
    lift_import_filters.assert_not_called()
