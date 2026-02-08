"""
Tests for causal analysis functionality.
"""

import pytest
import networkx as nx
from simulacrum.tools.causal import CausalAnalyzer
from simulacrum.validation.errors import ValidationError


class TestCausalAnalyzer:
    """Test suite for causal analysis."""

    @pytest.fixture
    def causal_analyzer(self):
        """Create causal analyzer instance."""
        return CausalAnalyzer()

    @pytest.fixture
    def simple_dag(self):
        """Simple DAG: A -> B -> C, A -> C"""
        return {
            "nodes": ["A", "B", "C"],
            "edges": [("A", "B"), ("B", "C"), ("A", "C")]
        }

    @pytest.fixture
    def confounded_dag(self):
        """Confounded DAG: C -> A, C -> B, A -> Y, B -> Y"""
        return {
            "nodes": ["C", "A", "B", "Y"],
            "edges": [("C", "A"), ("C", "B"), ("A", "Y"), ("B", "Y")]
        }

    def test_causal_analyzer_initialization(self):
        """Test causal analyzer initialization."""
        analyzer = CausalAnalyzer()
        assert analyzer is not None

    def test_analyze_causal_graph_simple(self, causal_analyzer, simple_dag):
        """Test basic causal graph analysis."""
        result = causal_analyzer.analyze_causal_graph(simple_dag)

        assert result["status"] == "completed"
        assert result["metadata"]["n_nodes"] == 3
        assert result["metadata"]["n_edges"] == 3
        assert result["metadata"]["is_dag"] is True

        graph_analysis = result["graph_analysis"]
        assert "nodes" in graph_analysis
        assert "node_details" in graph_analysis
        assert len(graph_analysis["node_details"]) == 3

    def test_analyze_causal_graph_confounded(self, causal_analyzer, confounded_dag):
        """Test causal graph with confounding."""
        result = causal_analyzer.analyze_causal_graph(confounded_dag)

        assert result["status"] == "completed"
        graph_analysis = result["graph_analysis"]

        # Check node details
        node_details = graph_analysis["node_details"]
        assert node_details["C"]["children"] == ["A", "B"]
        assert set(node_details["Y"]["parents"]) == {"A", "B"}

    def test_intervention_analysis(self, causal_analyzer, simple_dag):
        """Test intervention analysis."""
        request = {
            **simple_dag,
            "interventions": [{"target": "B"}]
        }

        result = causal_analyzer.analyze_causal_graph(request)
        interventions = result["interventions"]

        assert len(interventions) == 1
        intervention = interventions[0]
        assert intervention["target"] == "B"
        assert ("A", "B") in intervention["intervened_edges_removed"]
        assert "C" in intervention["affected_nodes"]

    def test_causal_queries(self, causal_analyzer, confounded_dag):
        """Test causal queries."""
        request = {
            **confounded_dag,
            "queries": [
                {
                    "type": "causal_effect",
                    "cause": "A",
                    "effect": "Y"
                },
                {
                    "type": "d_separation",
                    "cause": "A",
                    "effect": "B",
                    "conditioning_set": ["C"]
                }
            ]
        }

        result = causal_analyzer.analyze_causal_graph(request)
        queries = result["queries"]

        assert len(queries) == 2
        assert queries[0]["cause"] == "A"
        assert queries[0]["effect"] == "Y"
        assert "identifiable" in queries[0]

        assert queries[1]["query_type"] == "d_separation"
        assert "is_d_separated" in queries[1]

    def test_invalid_graph_not_dag(self, causal_analyzer):
        """Test error handling for non-DAG graphs."""
        # Create a cycle: A -> B -> C -> A
        request = {
            "nodes": ["A", "B", "C"],
            "edges": [("A", "B"), ("B", "C"), ("C", "A")]
        }

        with pytest.raises(ValidationError):
            causal_analyzer.analyze_causal_graph(request)

    def test_invalid_nodes_missing(self, causal_analyzer):
        """Test error handling for missing nodes."""
        request = {
            "nodes": [],
            "edges": [("A", "B")]
        }

        with pytest.raises(ValidationError):
            causal_analyzer.analyze_causal_graph(request)

    def test_invalid_edges_malformed(self, causal_analyzer):
        """Test error handling for malformed edges."""
        request = {
            "nodes": ["A", "B", "C"],
            "edges": [("A", "B", "C")]  # Too many elements
        }

        with pytest.raises(ValidationError):
            causal_analyzer.analyze_causal_graph(request)

    def test_invalid_edge_unknown_nodes(self, causal_analyzer):
        """Test error handling for edges with unknown nodes."""
        request = {
            "nodes": ["A", "B"],
            "edges": [("A", "C")]  # C not in nodes
        }

        with pytest.raises(ValidationError):
            causal_analyzer.analyze_causal_graph(request)

    def test_invalid_intervention_unknown_target(self, causal_analyzer, simple_dag):
        """Test error handling for intervention on unknown node."""
        request = {
            **simple_dag,
            "interventions": [{"target": "Z"}]  # Z not in graph
        }

        with pytest.raises(ValidationError):
            causal_analyzer.analyze_causal_graph(request)

    def test_invalid_query_missing_variables(self, causal_analyzer, simple_dag):
        """Test error handling for incomplete queries."""
        request = {
            **simple_dag,
            "queries": [{"type": "causal_effect"}]  # Missing cause/effect
        }

        with pytest.raises(ValidationError):
            causal_analyzer.analyze_causal_graph(request)

    def test_invalid_query_unknown_variables(self, causal_analyzer, simple_dag):
        """Test error handling for queries with unknown variables."""
        request = {
            **simple_dag,
            "queries": [{
                "type": "causal_effect",
                "cause": "Z",  # Z not in graph
                "effect": "A"
            }]
        }

        with pytest.raises(ValidationError):
            causal_analyzer.analyze_causal_graph(request)

    def test_d_separation_analysis(self, causal_analyzer):
        """Test d-separation analysis."""
        # Create a graph where A and B are d-separated given C
        # A <- C -> B
        request = {
            "nodes": ["A", "B", "C"],
            "edges": [("C", "A"), ("C", "B")],
            "queries": [{
                "type": "d_separation",
                "cause": "A",
                "effect": "B",
                "conditioning_set": ["C"]
            }]
        }

        result = causal_analyzer.analyze_causal_graph(request)
        query = result["queries"][0]

        assert query["is_d_separated"] is True

    def test_mediation_analysis(self, causal_analyzer):
        """Test mediation path analysis."""
        # A -> B -> C, A -> C (direct + mediated)
        request = {
            "nodes": ["A", "B", "C"],
            "edges": [("A", "B"), ("B", "C"), ("A", "C")],
            "queries": [{
                "type": "mediation",
                "cause": "A",
                "effect": "C"
            }]
        }

        result = causal_analyzer.analyze_causal_graph(request)
        query = result["queries"][0]

        assert query["has_mediation"] is True
        assert query["total_paths"] > 0
        assert query["indirect_paths"] > 0

    def test_graph_structure_analysis(self, causal_analyzer, simple_dag):
        """Test detailed graph structure analysis."""
        result = causal_analyzer.analyze_causal_graph(simple_dag)
        analysis = result["graph_analysis"]

        # Check basic properties
        assert analysis["n_nodes"] == 3
        assert analysis["n_edges"] == 3

        # Check node details
        node_details = analysis["node_details"]
        assert node_details["A"]["children"] == ["B", "C"]
        assert node_details["B"]["parents"] == ["A"]
        assert node_details["C"]["parents"] == ["A", "B"]

        # Check paths
        paths = analysis["paths"]
        assert paths["A->C"]["exists"] is True
        assert paths["C->A"]["exists"] is False  # No reverse path

    def test_empty_interventions_and_queries(self, causal_analyzer, simple_dag):
        """Test handling of empty interventions and queries."""
        result = causal_analyzer.analyze_causal_graph(simple_dag)

        assert result["interventions"] == []
        assert result["queries"] == []
        assert result["status"] == "completed"

    def test_multiple_interventions(self, causal_analyzer, simple_dag):
        """Test multiple interventions."""
        request = {
            **simple_dag,
            "interventions": [
                {"target": "A"},
                {"target": "B"}
            ]
        }

        result = causal_analyzer.analyze_causal_graph(request)
        interventions = result["interventions"]

        assert len(interventions) == 2
        assert interventions[0]["target"] == "A"
        assert interventions[1]["target"] == "B"

    def test_build_causal_graph(self, causal_analyzer):
        """Test graph building functionality."""
        nodes = ["X", "Y", "Z"]
        edges = [("X", "Y"), ("Y", "Z")]

        graph = causal_analyzer._build_causal_graph(nodes, edges)

        assert isinstance(graph, nx.DiGraph)
        assert set(graph.nodes()) == {"X", "Y", "Z"}
        assert set(graph.edges()) == {("X", "Y"), ("Y", "Z")}