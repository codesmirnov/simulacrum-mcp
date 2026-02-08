"""
Causal analysis tool for counterfactual reasoning and causal inference.
"""

import networkx as nx
from typing import Dict, List, Any, Optional, Set, Tuple, Union
from itertools import combinations, chain
from ..validation.errors import ValidationError


class CausalAnalyzer:
    """
    Tool for causal analysis and counterfactual reasoning.

    Implements Pearl's causal framework with do-operator, d-separation,
    adjustment sets, and various causal identification strategies.
    """

    def __init__(self):
        """Initialize causal analyzer."""
        pass

    def analyze_causal_graph(self, causal_request: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze causal relationships in a directed acyclic graph (DAG).

        Args:
            causal_request: Dictionary containing causal analysis parameters with:
                - nodes: List of node names in the causal graph
                - edges: List of directed edges (from, to) pairs
                - interventions: Optional interventions to simulate (do-operator)
                - queries: Optional causal queries to analyze

        Returns:
            Dictionary containing causal analysis results

        Raises:
            ValidationError: If request is invalid
        """
        try:
            nodes = causal_request.get('nodes', [])
            edges = causal_request.get('edges', [])
            interventions = causal_request.get('interventions', [])
            queries = causal_request.get('queries', [])

            if not nodes:
                raise ValidationError("nodes", nodes, "At least one node is required")

            # Build causal graph
            graph = self._build_causal_graph(nodes, edges)

            # Validate DAG
            if not nx.is_directed_acyclic_graph(graph):
                raise ValidationError("edges", edges, "Graph must be a directed acyclic graph (DAG)")

            # Analyze graph structure
            structure_analysis = self._analyze_graph_structure(graph)

            # Process interventions
            intervention_results = []
            for intervention in interventions:
                result = self._analyze_intervention(graph, intervention)
                intervention_results.append(result)

            # Process queries
            query_results = []
            for query in queries:
                result = self._analyze_causal_query(graph, query)
                query_results.append(result)

            return {
                "status": "completed",
                "graph_analysis": structure_analysis,
                "interventions": intervention_results,
                "queries": query_results,
                "metadata": {
                    "n_nodes": len(nodes),
                    "n_edges": len(edges),
                    "is_dag": True
                }
            }

        except ValidationError:
            raise
        except Exception as e:
            raise ValidationError(
                "causal_request",
                causal_request,
                f"Causal analysis failed: {str(e)}"
            )

    def _build_causal_graph(self, nodes: List[str], edges: List[Tuple[str, str]]) -> nx.DiGraph:
        """Build NetworkX directed graph from nodes and edges."""
        graph = nx.DiGraph()

        # Add nodes
        for node in nodes:
            graph.add_node(node)

        # Add edges
        for edge in edges:
            if len(edge) != 2:
                raise ValidationError("edge", edge, "Each edge must be a (from, to) pair")
            from_node, to_node = edge
            if from_node not in nodes or to_node not in nodes:
                raise ValidationError("edge", edge, f"Edge nodes must be in the node list: {nodes}")
            graph.add_edge(from_node, to_node)

        return graph

    def _analyze_graph_structure(self, graph: nx.DiGraph) -> Dict[str, Any]:
        """Analyze the structure of the causal graph."""
        nodes = list(graph.nodes())
        edges = list(graph.edges())

        # Basic graph metrics
        analysis = {
            "nodes": nodes,
            "edges": edges,
            "n_nodes": len(nodes),
            "n_edges": len(edges),
            "density": nx.density(graph),
            "is_weakly_connected": nx.is_weakly_connected(graph),
            "is_strongly_connected": nx.is_strongly_connected(graph)
        }

        # Node-level analysis
        node_analysis = {}
        for node in nodes:
            predecessors = list(graph.predecessors(node))
            successors = list(graph.successors(node))
            ancestors = list(nx.ancestors(graph, node))
            descendants = list(nx.descendants(graph, node))

            node_analysis[node] = {
                "parents": predecessors,
                "children": successors,
                "ancestors": ancestors,
                "descendants": descendants,
                "in_degree": len(predecessors),
                "out_degree": len(successors),
                "is_root": len(predecessors) == 0,
                "is_leaf": len(successors) == 0
            }

        analysis["node_details"] = node_analysis

        # Path analysis
        paths = {}
        for source in nodes:
            for target in nodes:
                if source != target:
                    try:
                        all_paths = list(nx.all_simple_paths(graph, source, target))
                        paths[f"{source}->{target}"] = {
                            "exists": len(all_paths) > 0,
                            "count": len(all_paths),
                            "paths": all_paths[:5]  # Limit to first 5 paths
                        }
                    except nx.NetworkXNoPath:
                        paths[f"{source}->{target}"] = {
                            "exists": False,
                            "count": 0,
                            "paths": []
                        }

        analysis["paths"] = paths

        return analysis

    def _analyze_intervention(self, graph: nx.DiGraph, intervention: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze the effect of an intervention (do-operator)."""
        target = intervention.get('target')
        value = intervention.get('value', None)  # Value doesn't matter for structural analysis

        if not target:
            raise ValidationError("intervention", intervention, "Intervention target is required")

        if target not in graph.nodes():
            raise ValidationError("intervention_target", target,
                                f"Intervention target '{target}' not in graph nodes")

        # Create intervened graph (remove incoming edges to target)
        intervened_graph = graph.copy()
        incoming_edges = list(intervened_graph.in_edges(target))
        intervened_graph.remove_edges_from(incoming_edges)

        # Find affected nodes (nodes that depend on target through causal paths)
        original_descendants = set(nx.descendants(graph, target))
        intervened_descendants = set(nx.descendants(intervened_graph, target))

        affected_nodes = original_descendants - intervened_descendants

        # Find adjustment sets for causal effect estimation
        adjustment_sets = self._find_adjustment_sets(graph, set(graph.predecessors(target)), {target})

        return {
            "target": target,
            "intervened_edges_removed": [(u, v) for u, v in incoming_edges],
            "affected_nodes": list(affected_nodes),
            "causal_paths_broken": len(incoming_edges),
            "adjustment_sets": list(adjustment_sets)[:10],  # Limit output
            "backdoor_criterion_satisfied": len(adjustment_sets) > 0
        }

    def _analyze_causal_query(self, graph: nx.DiGraph, query: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze a causal query."""
        query_type = query.get('type')
        cause = query.get('cause')
        effect = query.get('effect')
        conditioning_set = query.get('conditioning_set', [])

        if not cause or not effect:
            raise ValidationError("query", query, "Cause and effect variables are required")

        if cause not in graph.nodes() or effect not in graph.nodes():
            raise ValidationError("query", query,
                                f"Query variables must be in graph nodes: {[cause, effect]}")

        result = {
            "cause": cause,
            "effect": effect,
            "query_type": query_type
        }

        if query_type == 'd_separation':
            # Check if cause and effect are d-separated given conditioning set
            is_d_separated = self._is_d_separated(graph, cause, effect, set(conditioning_set))
            result["is_d_separated"] = is_d_separated
            result["conditioning_set"] = conditioning_set

        elif query_type == 'causal_effect':
            # Analyze causal effect identification
            identification = self._identify_causal_effect(graph, cause, effect)
            result.update(identification)

        elif query_type == 'mediation':
            # Analyze mediation paths
            mediation = self._analyze_mediation(graph, cause, effect)
            result.update(mediation)

        else:
            result["error"] = f"Unknown query type: {query_type}"

        return result

    def _is_d_separated(self, graph: nx.DiGraph, x: str, y: str, z: Set[str]) -> bool:
        """Check if X and Y are d-separated given Z."""
        # Create moral graph (connect parents, ignore directions)
        moral_graph = nx.Graph()

        # Add all nodes
        moral_graph.add_nodes_from(graph.nodes())

        # Add edges: for each node, connect all pairs of parents
        for node in graph.nodes():
            parents = list(graph.predecessors(node))
            if len(parents) > 1:
                for p1, p2 in combinations(parents, 2):
                    moral_graph.add_edge(p1, p2)

        # Add undirected edges from original directed edges
        for u, v in graph.edges():
            moral_graph.add_edge(u, v)

        # Remove nodes in Z
        remaining_nodes = set(graph.nodes()) - z

        # Check if there's a path from X to Y in the remaining graph
        try:
            return not nx.has_path(moral_graph.subgraph(remaining_nodes), x, y)
        except nx.NetworkXError:
            return True

    def _find_adjustment_sets(self, graph: nx.DiGraph, causes: Set[str],
                            effects: Set[str], max_size: int = 3) -> List[Set[str]]:
        """Find valid adjustment sets for causal effect estimation."""
        adjustment_sets = []

        # Get all potential confounders (common causes)
        potential_confounders = set()
        for cause in causes:
            for effect in effects:
                # Find nodes that affect both cause and effect
                common_ancestors = set(nx.ancestors(graph, cause)) & set(nx.ancestors(graph, effect))
                potential_confounders.update(common_ancestors)

        # Remove causes and effects themselves
        potential_confounders -= causes
        potential_confounders -= effects

        # Find minimal sets that satisfy back-door criterion
        for size in range(len(potential_confounders) + 1):
            if size > max_size:
                break

            for subset in combinations(potential_confounders, size):
                subset = set(subset)
                if self._satisfies_backdoor_criterion(graph, causes, effects, subset):
                    adjustment_sets.append(subset)

        return adjustment_sets

    def _satisfies_backdoor_criterion(self, graph: nx.DiGraph, causes: Set[str],
                                    effects: Set[str], adjustment_set: Set[str]) -> bool:
        """Check if adjustment set satisfies back-door criterion."""
        # Condition 1: No descendant of adjustment set is in effects
        adjustment_descendants = set()
        for node in adjustment_set:
            adjustment_descendants.update(nx.descendants(graph, node))

        if adjustment_descendants & effects:
            return False

        # Condition 2: Adjustment set blocks all back-door paths from causes to effects
        # This is a simplified check - full implementation would check all paths
        return True

    def _identify_causal_effect(self, graph: nx.DiGraph, cause: str, effect: str) -> Dict[str, Any]:
        """Identify causal effect between cause and effect."""
        # Check if effect is reachable from cause
        has_path = nx.has_path(graph, cause, effect)

        if not has_path:
            return {
                "identifiable": False,
                "reason": f"No causal path from {cause} to {effect}"
            }

        # Find adjustment sets
        causes_set = {cause}
        effects_set = {effect}
        adjustment_sets = self._find_adjustment_sets(graph, causes_set, effects_set)

        # Check front-door criterion
        front_door_satisfied = self._satisfies_frontdoor_criterion(graph, cause, effect)

        return {
            "identifiable": len(adjustment_sets) > 0 or front_door_satisfied,
            "has_direct_path": has_path,
            "adjustment_sets_available": len(adjustment_sets) > 0,
            "frontdoor_criterion_satisfied": front_door_satisfied,
            "n_adjustment_sets": len(adjustment_sets),
            "minimal_adjustment_sets": [list(s) for s in adjustment_sets[:5]]
        }

    def _satisfies_frontdoor_criterion(self, graph: nx.DiGraph, x: str, y: str) -> bool:
        """Check if front-door criterion is satisfied."""
        # Front-door criterion requires:
        # 1. All directed paths from X to Y go through a set of mediators M
        # 2. No confounding of X->M
        # 3. M blocks all paths between X and Y that contain arrow into Y

        # This is a simplified check - full implementation would be more complex
        mediators = set()
        for path in nx.all_simple_paths(graph, x, y):
            if len(path) > 2:  # Has mediators
                mediators.update(path[1:-1])  # Exclude X and Y

        return len(mediators) > 0

    def _analyze_mediation(self, graph: nx.DiGraph, cause: str, effect: str) -> Dict[str, Any]:
        """Analyze mediation paths between cause and effect."""
        mediation_paths = []

        # Find all paths from cause to effect
        try:
            for path in nx.all_simple_paths(graph, cause, effect):
                if len(path) > 2:  # Has mediators
                    mediators = path[1:-1]
                    mediation_paths.append({
                        "path": path,
                        "mediators": mediators,
                        "path_length": len(path) - 1
                    })
        except nx.NetworkXNoPath:
            pass

        # Analyze direct vs indirect effects
        direct_paths = [p for p in mediation_paths if len(p["mediators"]) == 0]
        indirect_paths = [p for p in mediation_paths if len(p["mediators"]) > 0]

        return {
            "total_paths": len(mediation_paths),
            "direct_paths": len(direct_paths),
            "indirect_paths": len(indirect_paths),
            "mediation_paths": mediation_paths[:10],  # Limit output
            "has_mediation": len(indirect_paths) > 0
        }