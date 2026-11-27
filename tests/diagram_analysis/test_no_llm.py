"""A ``no_llm`` run writes a valid analysis.json without initialising a model."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from agents.relation_edges import select_static_key_edges
from agents.agent_responses import AnalysisInsights, Relation, RelationCallSite, RelationEdge, SourceCodeReference
from diagram_analysis.diagram_generator import DiagramGenerator
from diagram_analysis.io_utils import load_analysis_metadata, load_full_analysis
from static_analyzer import StaticAnalysisResults
from static_analyzer.cfg import CallGraph
from static_analyzer.clustering import ClusterConnectionEdge, ClusterGroup, ClusterScopeResult, GroupConnection
from static_analyzer.config import Language, NodeType
from static_analyzer.node import Node

SOURCES = {
    "src/a.py": "def f1():\n    pass\n\n\ndef f2():\n    pass\n\n\ndef f3():\n    pass\n\n\ndef f4():\n    pass\n",
    "src/b.py": "def g1():\n    pass\n",
}
STARTS = {"a.f1": ("src/a.py", 1), "a.f2": ("src/a.py", 5), "a.f3": ("src/a.py", 9), "a.f4": ("src/a.py", 13)}
CALLS = {"a.f1": 1, "a.f2": 3, "a.f3": 1, "a.f4": 1}


def _generator(repo: Path, output_dir: Path) -> DiagramGenerator:
    for relative, text in SOURCES.items():
        (repo / relative).parent.mkdir(parents=True, exist_ok=True)
        (repo / relative).write_text(text)
    graph = CallGraph(language="python")
    for name, (path, start) in {**STARTS, "b.g1": ("src/b.py", 1)}.items():
        graph.add_node(Node(name, NodeType.FUNCTION, str(repo / path), start, start + 1))
    for name, calls in CALLS.items():
        graph.add_edge(name, "b.g1", [{"line": 100 + site, "column": 1} for site in range(calls)])

    scope = ClusterScopeResult(
        scope_id="root",
        graphs_by_language={"python": graph},
        groups=[
            ClusterGroup(
                group_id="1",
                name="alpha",
                cluster_ids=[1],
                symbol_members_by_language={"python": set(STARTS)},
            ),
            ClusterGroup(
                group_id="2",
                name="beta",
                cluster_ids=[2],
                symbol_members_by_language={"python": {"b.g1"}},
            ),
        ],
        connections=[
            GroupConnection(
                source_group_id="1",
                target_group_id="2",
                edges=[
                    ClusterConnectionEdge(language="python", source_qualified_name=name, target_qualified_name="b.g1")
                    for name in STARTS
                ],
            )
        ],
    )
    static_analysis = StaticAnalysisResults()
    static_analysis.add_cfg(Language.PYTHON, graph)
    static_analysis.add_references(Language.PYTHON, list(graph.nodes.values()))

    generator = DiagramGenerator(
        repo_location=repo,
        temp_folder=output_dir,
        repo_name="fixture",
        output_dir=output_dir,
        depth_cap=1,
        run_id="run",
        log_path="log",
        no_llm=True,
    )
    generator.static_analysis = static_analysis
    generator.clustering_hierarchy = scope
    generator.file_coverage_data = {
        "analyzed_files": list(SOURCES),
        "not_analyzed_files": [],
        "summary": {"total_files": 2, "analyzed": 2, "not_analyzed": 0, "not_analyzed_by_reason": {}},
    }
    return generator


@pytest.fixture
def no_llm_run(tmp_path: Path):
    repo, output_dir = tmp_path / "repo", tmp_path / "out"
    repo.mkdir()
    output_dir.mkdir()
    generator = _generator(repo, output_dir)
    with (
        patch("diagram_analysis.diagram_generator.initialize_agent_llm", side_effect=AssertionError("LLM used")),
        patch("agents.llm_config.initialize_agent_llm", side_effect=AssertionError("LLM used")),
        patch.object(DiagramGenerator, "_source_tree_hash", return_value="hash"),
        patch.object(DiagramGenerator, "_source_tree_fingerprint_map", return_value={}),
        patch.object(DiagramGenerator, "_persist_static_analysis_artifact"),
        patch.object(DiagramGenerator, "_write_file_coverage"),
    ):
        analysis_path = generator.generate_analysis()
    return generator, analysis_path, output_dir


def test_a_no_llm_run_writes_a_valid_analysis_without_a_model(no_llm_run) -> None:
    generator, analysis_path, output_dir = no_llm_run

    loaded = load_full_analysis(output_dir)
    assert loaded is not None
    root, _subs = loaded
    assert [component.component_id for component in root.components] == ["1", "2"]
    assert [component.name for component in root.components] == ["Alpha", "Beta"]
    assert all(component.description == "" for component in root.components)
    assert root.description == ""
    assert generator.scope_analysis_agent is None
    assert generator._agent_llm is None
    assert json.loads(analysis_path.read_text())["metadata"]["format_version"] == "v1"


def test_a_no_llm_run_records_that_no_model_was_used(no_llm_run) -> None:
    _generator_, _path, output_dir = no_llm_run

    metadata = load_analysis_metadata(output_dir)

    assert metadata is not None
    assert metadata["llm"] == {"mode": "none"}


def test_a_no_llm_run_keeps_the_busiest_edges_as_key_edges_in_a_fixed_order(no_llm_run) -> None:
    _generator_, _path, output_dir = no_llm_run

    loaded = load_full_analysis(output_dir)
    assert loaded is not None
    (relation,) = loaded[0].components_relations

    assert relation.relation == "calls"
    assert [edge.source.qualified_name for edge in relation.key_edges] == ["a.f2", "a.f1", "a.f3"]
    assert all(edge.description == "" for edge in relation.key_edges)
    assert len(relation.all_edges) == 4


def test_a_no_llm_generator_refuses_a_grouper_that_needs_a_model(tmp_path: Path, monkeypatch) -> None:
    generator = _generator(tmp_path, tmp_path)
    monkeypatch.setenv("CODEBOARDING_GROUPER", "planner")
    with patch("diagram_analysis.diagram_generator.GROUPER_ENV", "CODEBOARDING_GROUPER"):
        with pytest.raises(ValueError, match="needs a model"):
            generator._grouper()


def test_key_edges_break_ties_by_source_then_target_method_key(tmp_path: Path) -> None:
    def edge(source: str, target: str, sites: int) -> RelationEdge:
        def reference(name: str) -> SourceCodeReference:
            return SourceCodeReference(qualified_name=name, reference_file=str(tmp_path / f"{name}.py"))

        return RelationEdge(
            source=reference(source),
            target=reference(target),
            call_sites=[RelationCallSite(line=line, column=1) for line in range(sites)],
        )

    relation = Relation(
        relation="calls",
        src_name="A",
        dst_name="B",
        all_edges=[edge("z", "t", 2), edge("b", "t", 2), edge("a", "u", 2), edge("a", "t", 2), edge("q", "t", 9)],
    )
    analysis = AnalysisInsights(description="", components=[], components_relations=[relation])

    select_static_key_edges(analysis, tmp_path)

    assert [(e.source.qualified_name, e.target.qualified_name) for e in relation.key_edges] == [
        ("q", "t"),
        ("a", "t"),
        ("a", "u"),
    ]
