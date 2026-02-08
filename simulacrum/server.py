"""
MCP Server for Simulacrum - Reality Engine for AI Systems.

This server provides Model Context Protocol (MCP) integration for Cursor AI,
enabling access to advanced simulation and analysis tools.
"""

import logging
from typing import Any, Dict
from mcp.server import FastMCP

from .tools.dynamics import DynamicsSimulator
from .tools.feedback import FeedbackAnalyzer
from .tools.belief import BeliefDynamics
from .tools.game_theory import GameTheoryDynamics
from .tools.probability import ProbabilityAnalyzer
from .tools.chaos import ChaosAnalyzer
from .tools.comparison import ScenarioComparator
from .tools.vector_analysis import VectorAnalyzer
from .tools.monte_carlo import MonteCarloSimulator
from .tools.optimization import Optimizer
from .tools.causal import CausalAnalyzer
from .tools.network import NetworkAnalyzer
from .tools.sensitivity import SensitivityAnalyzer
from .tools.format_help import FormatHelpProvider
from .validation.errors import ValidationError

logger = logging.getLogger(__name__)

# Initialize FastMCP app
app = FastMCP(
    name="simulacrum-mcp",
    instructions="Reality Engine for AI Systems - Advanced simulation and analysis tools"
)

# Initialize tools
dynamics_simulator = DynamicsSimulator()
feedback_analyzer = FeedbackAnalyzer()
belief_dynamics = BeliefDynamics()
game_theory_dynamics = GameTheoryDynamics()
probability_analyzer = ProbabilityAnalyzer()
chaos_analyzer = ChaosAnalyzer()
scenario_comparator = ScenarioComparator()
vector_analyzer = VectorAnalyzer()
monte_carlo_simulator = MonteCarloSimulator()
optimizer = Optimizer()
causal_analyzer = CausalAnalyzer()
network_analyzer = NetworkAnalyzer()
sensitivity_analyzer = SensitivityAnalyzer()
format_help_provider = FormatHelpProvider()


def _format_dict_result(result: Dict[str, Any], indent: int = 0) -> str:
    """Format dictionary result for display."""
    lines = []
    prefix = "  " * indent

    for key, value in result.items():
        if isinstance(value, dict):
            lines.append(f"{prefix}{key}:")
            lines.append(_format_dict_result(value, indent + 1))
        elif isinstance(value, list):
            lines.append(f"{prefix}{key}:")
            for item in value[:5]:  # Limit list display
                if isinstance(item, dict):
                    lines.append(_format_dict_result(item, indent + 1))
                else:
                    lines.append(f"{prefix}  - {item}")
            if len(value) > 5:
                lines.append(f"{prefix}  ... and {len(value) - 5} more items")
        else:
            lines.append(f"{prefix}{key}: {value}")

    return "\n".join(lines)


def _get_enhanced_error_message(tool_name: str, error: ValidationError) -> str:
    """
    Generate enhanced error message with format help and examples.

    Args:
        tool_name: Name of the tool that failed
        error: ValidationError that occurred

    Returns:
        Enhanced error message with format help
    """
    error_msg = f"❌ Validation Error in {tool_name}:\n{error.message}\n"

    # Try to get format help for this tool
    try:
        format_info = format_help_provider.get_tool_formats(tool_name)
        if tool_name in format_info:
            tool_spec = format_info[tool_name]

            error_msg += f"\n📖 Correct Format for {tool_name}:\n"
            error_msg += f"Description: {tool_spec['description']}\n\n"

            # Add input format info
            if 'input_format' in tool_spec:
                input_format = tool_spec['input_format']

                if input_format.get('type') == 'multiple_parameters':
                    error_msg += "This tool accepts MULTIPLE SEPARATE PARAMETERS:\n"
                    if 'parameters' in input_format:
                        for param_name, param_spec in input_format['parameters'].items():
                            error_msg += f"  • {param_name}: {param_spec.get('description', '')}\n"
                            if 'default' in param_spec:
                                error_msg += f"    Default: {param_spec['default']}\n"
                            if 'item_format' in param_spec:
                                error_msg += f"    Item format: {_format_dict_result(param_spec['item_format'], 3)}\n"
                            error_msg += "\n"
                else:
                    error_msg += "Required Input Format:\n"
                    error_msg += _format_dict_result(input_format, 1)
                    error_msg += "\n"

            # Add examples if available
            if 'examples' in tool_spec and tool_spec['examples']:
                error_msg += "💡 Example Usage:\n"
                for i, example in enumerate(tool_spec['examples'][:2]):  # Show up to 2 examples
                    error_msg += f"\nExample {i+1}: {example['description']}\n"

                    # Check if example has 'parameters' (for multi-param tools) or 'data' (for single-param tools)
                    if 'parameters' in example:
                        error_msg += "Parameters:\n"
                        for param_name, param_value in example['parameters'].items():
                            error_msg += f"  {param_name}:\n"
                            if isinstance(param_value, (list, dict)):
                                error_msg += _format_dict_result(param_value, 2)
                            else:
                                error_msg += f"    {param_value}\n"
                    elif 'data' in example:
                        error_msg += "Input data:\n"
                        error_msg += _format_dict_result(example['data'], 1)

                    error_msg += "\n"

                if len(tool_spec['examples']) > 2:
                    error_msg += f"... and {len(tool_spec['examples']) - 2} more examples\n"

            error_msg += f"\n🔧 Tip: Use 'get_tool_formats(\"{tool_name}\")' to see complete format specifications.\n"

    except Exception as format_error:
        error_msg += f"\n⚠️  Could not retrieve format help: {str(format_error)}\n"

    return error_msg


# Tool definitions
@app.tool()
async def get_tool_formats(tool_name: str = None) -> str:
    """
    Get detailed format specifications and examples for simulacrum tools.

    Use this tool to understand the correct input format for any simulacrum tool
    before using it. This helps avoid validation errors by providing complete
    examples and field specifications.

    Args:
        tool_name: Name of specific tool to get formats for, or None for all tools.
                  Available tools: simulate_dynamics, compare_scenarios, analyze_feedback_loops,
                  simulate_belief_dynamics, analyze_game_theory_dynamics, analyze_probability,
                  analyze_chaos, vector_addition, multidimensional_vector_analysis, simulate_monte_carlo,
                  optimize, analyze_causal_graph, analyze_network, analyze_sensitivity

    Returns:
        Detailed format specifications with examples and field descriptions
    """
    try:
        formats = format_help_provider.get_tool_formats(tool_name)
        return f"Format specifications:\n\n{_format_dict_result(formats)}"
    except Exception as e:
        logger.error(f"Format help failed: {str(e)}")
        return f"Error retrieving format help: {str(e)}"


@app.tool()
async def simulate_dynamics(scenario_data: Dict[str, Any]) -> str:
    """
    Execute system dynamics simulation.

    This is the main simulation tool that allows modeling complex systems
    using differential equations and feedback loops.

    Args:
        scenario_data: Dictionary containing scenario definition with:
            - name: Scenario name (string)
            - description: Optional description (string)
            - variables: List of variable definitions (list)
            - equations: List of equation definitions (list)
            - config: Optional simulation configuration (dict)

    Returns:
        Simulation results including time series data and analysis
    """
    try:
        result = dynamics_simulator.simulate_dynamics(scenario_data)
        return f"Simulation completed successfully.\n\n{_format_dict_result(result)}"
    except ValidationError as e:
        return _get_enhanced_error_message("simulate_dynamics", e)
    except Exception as e:
        logger.error(f"Simulation failed: {str(e)}")
        return f"Simulation Error: {str(e)}\n\nTip: Use get_tool_formats('simulate_dynamics') for correct input format."


@app.tool()
async def compare_scenarios(scenarios_data: list) -> str:
    """
    Compare multiple simulation scenarios (A/B testing for reality).

    Enables comparative analysis of different assumptions, parameters, or model structures
    to understand how changes affect outcomes.

    Args:
        scenarios_data: List of scenario definitions to compare

    Returns:
        Comparison results including similarity metrics and key differences
    """
    try:
        result = scenario_comparator.compare_scenarios(scenarios_data)
        return f"Scenario comparison completed.\n\n{_format_dict_result(result)}"
    except ValidationError as e:
        return _get_enhanced_error_message("compare_scenarios", e)
    except Exception as e:
        logger.error(f"Comparison failed: {str(e)}")
        return f"Comparison Error: {str(e)}\n\nTip: Use get_tool_formats('compare_scenarios') for correct input format."


@app.tool()
async def analyze_feedback_loops(scenario_data: Dict[str, Any]) -> str:
    """
    Analyze feedback loops in dynamic systems.

    Identifies reinforcing and balancing loops, analyzes their impact
    on system behavior, and provides insights for system understanding.

    Args:
        scenario_data: Scenario definition for feedback loop analysis

    Returns:
        Feedback loop analysis including loop classification and system insights
    """
    try:
        result = feedback_analyzer.analyze_feedback_loops(scenario_data)
        return f"Feedback loop analysis completed.\n\n{_format_dict_result(result)}"
    except ValidationError as e:
        return _get_enhanced_error_message("analyze_feedback_loops", e)
    except Exception as e:
        logger.error(f"Feedback analysis failed: {str(e)}")
        return f"Analysis Error: {str(e)}\n\nTip: Use get_tool_formats('analyze_feedback_loops') for correct input format."


@app.tool()
async def simulate_belief_dynamics(agents_data: list, interactions: list, time_steps: int = 100) -> str:
    """
    Simulate belief evolution among agents (Theory of Mind).

    Models how agents update their beliefs through social interactions,
    enabling analysis of complex social dynamics and decision-making.

    Args:
        agents_data: List of agent belief state definitions
        interactions: List of interaction patterns between agents
        time_steps: Number of time steps to simulate (default: 100)

    Returns:
        Belief evolution trajectories and social dynamics analysis
    """
    try:
        result = belief_dynamics.simulate_belief_dynamics(agents_data, interactions, time_steps)
        return f"Belief dynamics simulation completed.\n\n{_format_dict_result(result)}"
    except ValidationError as e:
        return _get_enhanced_error_message("simulate_belief_dynamics", e)
    except Exception as e:
        logger.error(f"Belief simulation failed: {str(e)}")
        return f"Simulation Error: {str(e)}\n\nTip: Use get_tool_formats('simulate_belief_dynamics') for correct input format."


@app.tool()
async def analyze_game_theory_dynamics(game_definition: Dict[str, Any]) -> str:
    """
    Analyze strategic interactions using game theory.

    Supports equilibrium analysis, learning dynamics, and strategic stability
    assessment for understanding rational behavior in competitive situations.

    Args:
        game_definition: Game definition with players, strategies, and payoffs

    Returns:
        Game theory analysis including equilibria and strategic insights
    """
    try:
        result = game_theory_dynamics.analyze_game_theory_dynamics(game_definition)
        return f"Game theory analysis completed.\n\n{_format_dict_result(result)}"
    except ValidationError as e:
        return _get_enhanced_error_message("analyze_game_theory_dynamics", e)
    except Exception as e:
        logger.error(f"Game theory analysis failed: {str(e)}")
        return f"Analysis Error: {str(e)}\n\nTip: Use get_tool_formats('analyze_game_theory_dynamics') for correct input format."


@app.tool()
async def analyze_probability(analysis_request: Dict[str, Any]) -> str:
    """
    Perform probabilistic analysis and Bayesian reasoning.

    Enables quantitative assessment of uncertainty, hypothesis testing,
    and evidence-based decision making.

    Args:
        analysis_request: Analysis specification with type and parameters

    Returns:
        Probabilistic analysis results
    """
    try:
        result = probability_analyzer.analyze_probability(analysis_request)
        return f"Probability analysis completed.\n\n{_format_dict_result(result)}"
    except ValidationError as e:
        return _get_enhanced_error_message("analyze_probability", e)
    except Exception as e:
        logger.error(f"Probability analysis failed: {str(e)}")
        return f"Analysis Error: {str(e)}\n\nTip: Use get_tool_formats('analyze_probability') for correct input format."


@app.tool()
async def analyze_chaos(time_series_data: Dict[str, Any]) -> str:
    """
    Analyze time series for chaotic behavior and black swan detection.

    Identifies system instabilities, early warning signals, and potential
    catastrophic changes using chaos theory and nonlinear dynamics.

    Args:
        time_series_data: Time series data for chaos analysis

    Returns:
        Chaos analysis including stability assessment and risk evaluation
    """
    try:
        result = chaos_analyzer.analyze_chaos(time_series_data)
        return f"Chaos analysis completed.\n\n{_format_dict_result(result)}"
    except ValidationError as e:
        return _get_enhanced_error_message("analyze_chaos", e)
    except Exception as e:
        logger.error(f"Chaos analysis failed: {str(e)}")
        return f"Analysis Error: {str(e)}\n\nTip: Use get_tool_formats('analyze_chaos') for correct input format."


@app.tool()
async def vector_addition(vectors: list, strengths: list, axis_names: Dict[str, str] = None, normalize: bool = False) -> str:
    """
    Perform 2D vector addition of concepts with strength weighting.

    Combines multiple 2D vectors representing concepts, each with associated
    strength values. Vectors are normalized to unit length before strength
    application, ensuring fair combination regardless of original magnitude.

    Args:
        vectors: List of 2D vectors with x, y coordinates and names
        strengths: List of strength values for each vector
        axis_names: Optional names for X and Y axes
        normalize: Whether to normalize the resultant vector to unit length

    Returns:
        Complete vector addition analysis including resultant vector and contributions
    """
    try:
        result = vector_analyzer.vector_addition(vectors, strengths, axis_names, normalize)
        return f"Vector addition completed successfully.\n\n{_format_dict_result(result)}"
    except ValidationError as e:
        return _get_enhanced_error_message("vector_addition", e)
    except Exception as e:
        logger.error(f"Vector addition failed: {str(e)}")
        return f"Vector Addition Error: {str(e)}\n\nTip: Use get_tool_formats('vector_addition') for correct input format."


@app.tool()
async def multidimensional_vector_analysis(vectors: list, strengths: list, normalize: bool = False, top_dimensions: int = 10, projection_axes: list = None) -> str:
    """
    Perform multidimensional vector analysis for complex concept relationships.

    Analyzes relationships in high-dimensional spaces, identifying conflicts,
    coalitions, winners, and losers based on vector alignments and strengths.

    Args:
        vectors: List of multidimensional vectors with components
        strengths: List of strength values for each vector
        normalize: Whether to normalize the resultant vector
        top_dimensions: Number of top dimensions to display
        projection_axes: Optional 2-axis projection for visualization

    Returns:
        Comprehensive analysis including dimension contributions, conflict/coalition analysis, and player outcomes
    """
    try:
        result = vector_analyzer.multidimensional_vector_analysis(vectors, strengths, normalize, top_dimensions, projection_axes)
        return f"Multidimensional vector analysis completed.\n\n{_format_dict_result(result)}"
    except ValidationError as e:
        return _get_enhanced_error_message("multidimensional_vector_analysis", e)
    except Exception as e:
        logger.error(f"Multidimensional analysis failed: {str(e)}")
        return f"Multidimensional Analysis Error: {str(e)}\n\nTip: Use get_tool_formats('multidimensional_vector_analysis') for correct input format."


@app.tool()
async def optimize(optimization_request: Dict[str, Any]) -> str:
    """
    Execute mathematical optimization for decision analysis.

    Performs linear programming, nonlinear optimization, and multi-objective
    optimization with support for various constraint types and algorithms.

    Args:
        optimization_request: Dictionary containing optimization parameters with:
            - objective: Objective function or expression to minimize/maximize
            - variables: Variable definitions with bounds
            - constraints: List of constraint definitions (equality/inequality)
            - optimization_type: "linear", "nonlinear", or "multi_objective"
            - method: Optimization algorithm (optional, default: "SLSQP")
            - initial_guess: Starting point for nonlinear optimization

    Returns:
        Optimization results including optimal values and convergence information
    """
    try:
        result = optimizer.optimize(optimization_request)
        return f"Optimization completed successfully.\n\n{_format_dict_result(result)}"
    except ValidationError as e:
        return _get_enhanced_error_message("optimize", e)
    except Exception as e:
        logger.error(f"Optimization failed: {str(e)}")
        return f"Optimization Error: {str(e)}\n\nTip: Use get_tool_formats('optimize') for correct input format."


@app.tool()
async def analyze_causal_graph(causal_request: Dict[str, Any]) -> str:
    """
    Analyze causal relationships and perform counterfactual reasoning.

    Implements Pearl's causal framework with interventions (do-operator),
    d-separation analysis, and causal effect identification.

    Args:
        causal_request: Dictionary containing causal analysis parameters with:
            - nodes: List of node names in the causal graph
            - edges: List of directed edges (from, to) pairs
            - interventions: Optional interventions to simulate
            - queries: Optional causal queries to analyze

    Returns:
        Causal analysis results including graph structure and intervention effects
    """
    try:
        result = causal_analyzer.analyze_causal_graph(causal_request)
        return f"Causal analysis completed successfully.\n\n{_format_dict_result(result)}"
    except ValidationError as e:
        return _get_enhanced_error_message("analyze_causal_graph", e)
    except Exception as e:
        logger.error(f"Causal analysis failed: {str(e)}")
        return f"Causal Analysis Error: {str(e)}\n\nTip: Use get_tool_formats('analyze_causal_graph') for correct input format."


@app.tool()
async def analyze_network(network_request: Dict[str, Any]) -> str:
    """
    Analyze network structure and connectivity patterns.

    Performs centrality analysis, community detection, path analysis,
    and vulnerability assessment for network graphs.

    Args:
        network_request: Dictionary containing network analysis parameters with:
            - nodes: List of node identifiers
            - edges: List of (source, target) or (source, target, weight) tuples
            - analysis_types: List of analysis types ("centrality", "communities", "paths", "vulnerability")
            - directed: Whether the graph is directed (default: False)

    Returns:
        Network analysis results including centrality measures and community structure
    """
    try:
        result = network_analyzer.analyze_network(network_request)
        return f"Network analysis completed successfully.\n\n{_format_dict_result(result)}"
    except ValidationError as e:
        return _get_enhanced_error_message("analyze_network", e)
    except Exception as e:
        logger.error(f"Network analysis failed: {str(e)}")
        return f"Network Analysis Error: {str(e)}\n\nTip: Use get_tool_formats('analyze_network') for correct input format."


@app.tool()
async def analyze_sensitivity(sensitivity_request: Dict[str, Any]) -> str:
    """
    Perform sensitivity analysis to understand parameter importance.

    Analyzes how model outputs depend on input parameters using various methods
    including Sobol indices, Morris screening, and correlation analysis.

    Args:
        sensitivity_request: Dictionary containing sensitivity analysis parameters with:
            - model: Function or expression to analyze
            - parameters: Dict mapping parameter names to their ranges/distributions
            - method: Analysis method ("sobol", "morris", "correlation", "tornado")
            - n_samples: Number of samples for Monte Carlo analysis
            - output_variable: Specific output to analyze

    Returns:
        Sensitivity analysis results including parameter rankings and importance measures
    """
    try:
        result = sensitivity_analyzer.analyze_sensitivity(sensitivity_request)
        return f"Sensitivity analysis completed successfully.\n\n{_format_dict_result(result)}"
    except ValidationError as e:
        return _get_enhanced_error_message("analyze_sensitivity", e)
    except Exception as e:
        logger.error(f"Sensitivity analysis failed: {str(e)}")
        return f"Sensitivity Analysis Error: {str(e)}\n\nTip: Use get_tool_formats('analyze_sensitivity') for correct input format."


@app.tool()
async def simulate_monte_carlo(simulation_request: Dict[str, Any]) -> str:
    """
    Execute Monte Carlo simulation for uncertainty analysis.

    Performs stochastic modeling by running thousands of simulations with random
    parameter values drawn from specified probability distributions.

    Args:
        simulation_request: Dictionary containing simulation parameters with:
            - model: Function or string expression to evaluate
            - parameter_distributions: Dict mapping parameter names to distribution specs
            - n_iterations: Number of simulation runs (default: 10000)
            - output_variables: List of variables to track (optional)
            - confidence_levels: List of confidence levels for intervals (default: [0.95])

    Returns:
        Simulation results including statistical analysis and risk metrics
    """
    try:
        result = monte_carlo_simulator.simulate_monte_carlo(simulation_request)
        return f"Monte Carlo simulation completed successfully.\n\n{_format_dict_result(result)}"
    except ValidationError as e:
        return _get_enhanced_error_message("simulate_monte_carlo", e)
    except Exception as e:
        logger.error(f"Monte Carlo simulation failed: {str(e)}")
        return f"Monte Carlo Simulation Error: {str(e)}\n\nTip: Use get_tool_formats('simulate_monte_carlo') for correct input format."


if __name__ == "__main__":
    # Run the MCP server
    app.run()