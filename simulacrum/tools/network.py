"""
Network analysis tool for graph theory and social network analysis.
"""

import networkx as nx
from typing import Dict, List, Any, Optional, Tuple, Set, Union
from ..validation.errors import ValidationError

try:
    from community import community_louvain
    HAS_COMMUNITY = True
except ImportError:
    HAS_COMMUNITY = False


class NetworkAnalyzer:
    """
    Tool for analyzing networks and graphs.

    Provides centrality measures, community detection, path analysis,
    and vulnerability assessment for network structures.
    """

    def __init__(self):
        """Initialize network analyzer."""
        pass

    def analyze_network(self, network_request: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze network structure and properties.

        Args:
            network_request: Dictionary containing network analysis parameters with:
                - nodes: List of node identifiers
                - edges: List of (source, target) or (source, target, weight) tuples
                - analysis_types: List of analysis types to perform
                - directed: Whether the graph is directed (default: False)

        Returns:
            Dictionary containing network analysis results

        Raises:
            ValidationError: If request is invalid
        """
        try:
            nodes = network_request.get('nodes', [])
            edges = network_request.get('edges', [])
            analysis_types = network_request.get('analysis_types', ['centrality'])
            directed = network_request.get('directed', False)

            if not nodes and not edges:
                raise ValidationError("network", network_request,
                                    "Either nodes or edges must be provided")

            # Build network
            graph = self._build_network(nodes, edges, directed)

            # Perform requested analyses
            results = {}

            for analysis_type in analysis_types:
                if analysis_type == 'centrality':
                    results['centrality'] = self._analyze_centrality(graph)
                elif analysis_type == 'communities':
                    results['communities'] = self._detect_communities(graph)
                elif analysis_type == 'paths':
                    results['paths'] = self._analyze_paths(graph)
                elif analysis_type == 'vulnerability':
                    results['vulnerability'] = self._analyze_vulnerability(graph)
                elif analysis_type == 'structure':
                    results['structure'] = self._analyze_structure(graph)
                else:
                    results[f'unknown_{analysis_type}'] = {"error": f"Unknown analysis type: {analysis_type}"}

            return {
                "status": "completed",
                "results": results,
                "metadata": {
                    "n_nodes": len(graph.nodes()),
                    "n_edges": len(graph.edges()),
                    "directed": directed,
                    "analysis_types": analysis_types
                }
            }

        except ValidationError:
            raise
        except Exception as e:
            raise ValidationError(
                "network_request",
                network_request,
                f"Network analysis failed: {str(e)}"
            )

    def _build_network(self, nodes: List[Any], edges: List[Tuple],
                      directed: bool) -> Union[nx.Graph, nx.DiGraph]:
        """Build NetworkX graph from nodes and edges."""
        if directed:
            graph = nx.DiGraph()
        else:
            graph = nx.Graph()

        # Add nodes
        for node in nodes:
            graph.add_node(node)

        # Add edges
        for edge in edges:
            if len(edge) == 2:
                graph.add_edge(edge[0], edge[1])
            elif len(edge) == 3:
                graph.add_edge(edge[0], edge[1], weight=edge[2])
            else:
                raise ValidationError("edge", edge,
                                    "Edge must be (source, target) or (source, target, weight)")

        return graph

    def _analyze_centrality(self, graph: Union[nx.Graph, nx.DiGraph]) -> Dict[str, Any]:
        """Analyze centrality measures."""
        results = {}

        # Degree centrality
        degree_centrality = nx.degree_centrality(graph)
        results['degree_centrality'] = dict(sorted(degree_centrality.items(),
                                                 key=lambda x: x[1], reverse=True)[:10])

        # Betweenness centrality
        betweenness_centrality = nx.betweenness_centrality(graph)
        results['betweenness_centrality'] = dict(sorted(betweenness_centrality.items(),
                                                       key=lambda x: x[1], reverse=True)[:10])

        # Closeness centrality
        closeness_centrality = nx.closeness_centrality(graph)
        results['closeness_centrality'] = dict(sorted(closeness_centrality.items(),
                                                    key=lambda x: x[1], reverse=True)[:10])

        # Eigenvector centrality (if applicable)
        try:
            eigenvector_centrality = nx.eigenvector_centrality(graph, max_iter=1000)
            results['eigenvector_centrality'] = dict(sorted(eigenvector_centrality.items(),
                                                          key=lambda x: x[1], reverse=True)[:10])
        except:
            results['eigenvector_centrality'] = {"error": "Not applicable for this graph"}

        # Katz centrality (if applicable)
        try:
            katz_centrality = nx.katz_centrality(graph, max_iter=1000)
            results['katz_centrality'] = dict(sorted(katz_centrality.items(),
                                                   key=lambda x: x[1], reverse=True)[:10])
        except:
            results['katz_centrality'] = {"error": "Not applicable for this graph"}

        return results

    def _detect_communities(self, graph: Union[nx.Graph, nx.DiGraph]) -> Dict[str, Any]:
        """Detect communities in the network."""
        # Convert to undirected for community detection
        undirected_graph = graph.to_undirected() if isinstance(graph, nx.DiGraph) else graph

        if not HAS_COMMUNITY:
            return {"error": "Community detection requires python-louvain package"}

        try:
            # Louvain method
            partition = community_louvain.best_partition(undirected_graph)
            communities = {}
            for node, community_id in partition.items():
                if community_id not in communities:
                    communities[community_id] = []
                communities[community_id].append(node)

            # Calculate modularity
            modularity = community_louvain.modularity(partition, undirected_graph)

            return {
                "method": "louvain",
                "communities": communities,
                "n_communities": len(communities),
                "modularity": modularity
            }
        except Exception as e:
            return {"error": f"Community detection failed: {str(e)}"}

    def _analyze_paths(self, graph: Union[nx.Graph, nx.DiGraph]) -> Dict[str, Any]:
        """Analyze paths and connectivity."""
        results = {}

        # Shortest paths between key nodes (sample)
        nodes_list = list(graph.nodes())[:10]  # Limit to first 10 nodes

        shortest_paths = {}
        for i, source in enumerate(nodes_list):
            for j, target in enumerate(nodes_list):
                if i != j:
                    try:
                        path_length = nx.shortest_path_length(graph, source, target)
                        shortest_paths[f"{source}->{target}"] = path_length
                    except nx.NetworkXNoPath:
                        shortest_paths[f"{source}->{target}"] = None

        results['shortest_paths'] = shortest_paths

        # Diameter and radius (if connected)
        try:
            if nx.is_connected(graph.to_undirected()):
                diameter = nx.diameter(graph)
                radius = nx.radius(graph)
                results['diameter'] = diameter
                results['radius'] = radius
            else:
                results['diameter'] = None
                results['radius'] = None
                results['note'] = "Graph is not connected"
        except:
            results['diameter'] = None
            results['radius'] = None

        # Average shortest path length
        try:
            avg_path_length = nx.average_shortest_path_length(graph)
            results['average_path_length'] = avg_path_length
        except:
            results['average_path_length'] = None

        return results

    def _analyze_vulnerability(self, graph: Union[nx.Graph, nx.DiGraph]) -> Dict[str, Any]:
        """Analyze network vulnerability and critical nodes."""
        results = {}

        # Node criticality based on betweenness
        betweenness = nx.betweenness_centrality(graph)
        critical_nodes = sorted(betweenness.items(), key=lambda x: x[1], reverse=True)[:5]

        results['critical_nodes'] = [{"node": node, "betweenness": score}
                                   for node, score in critical_nodes]

        # Edge criticality
        edge_betweenness = nx.edge_betweenness_centrality(graph)
        critical_edges = sorted(edge_betweenness.items(), key=lambda x: x[1], reverse=True)[:5]

        results['critical_edges'] = [{"edge": edge, "betweenness": score}
                                   for edge, score in critical_edges]

        # Connectivity analysis
        undirected_graph = graph.to_undirected()
        if nx.is_connected(undirected_graph):
            results['original_components'] = 1

            # Simulate node removals
            node_connectivity = []
            for node in critical_nodes[:3]:  # Test top 3 critical nodes
                temp_graph = undirected_graph.copy()
                temp_graph.remove_node(node[0])
                components = nx.number_connected_components(temp_graph)
                node_connectivity.append({
                    "node": node[0],
                    "components_after_removal": components
                })

            results['node_removal_impact'] = node_connectivity
        else:
            results['original_components'] = nx.number_connected_components(undirected_graph)

        return results

    def _analyze_structure(self, graph: Union[nx.Graph, nx.DiGraph]) -> Dict[str, Any]:
        """Analyze network structure."""
        results = {}

        # Basic metrics
        results['n_nodes'] = len(graph.nodes())
        results['n_edges'] = len(graph.edges())
        results['density'] = nx.density(graph)

        # Clustering
        try:
            clustering = nx.clustering(graph.to_undirected())
            results['average_clustering'] = sum(clustering.values()) / len(clustering)
            results['transitivity'] = nx.transitivity(graph)
        except:
            results['clustering'] = {"error": "Clustering calculation failed"}

        # Degree distribution
        degrees = [d for n, d in graph.degree()]
        if degrees:
            results['degree_stats'] = {
                'mean': sum(degrees) / len(degrees),
                'max': max(degrees),
                'min': min(degrees)
            }

        # Connected components
        undirected_graph = graph.to_undirected()
        components = list(nx.connected_components(undirected_graph))
        results['n_components'] = len(components)
        results['component_sizes'] = [len(comp) for comp in components]

        return results