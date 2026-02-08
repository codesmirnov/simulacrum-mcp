"""
Monte Carlo simulation tool for stochastic modeling and uncertainty analysis.
"""

import numpy as np
import re
from typing import Dict, List, Any, Optional, Callable, Union
from scipy import stats
from ..validation.errors import ValidationError


class MonteCarloSimulator:
    """
    Tool for Monte Carlo simulation and uncertainty analysis.

    Enables stochastic modeling by running thousands of simulations
    with random parameter values drawn from specified distributions.
    """

    def __init__(self, random_seed: Optional[int] = None):
        """
        Initialize Monte Carlo simulator.

        Args:
            random_seed: Random seed for reproducibility
        """
        self.random_seed = random_seed
        if random_seed is not None:
            np.random.seed(random_seed)

    def simulate_monte_carlo(self, simulation_request: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute Monte Carlo simulation.

        Args:
            simulation_request: Dictionary containing simulation parameters with:
                - model: Function or string expression to evaluate
                - parameter_distributions: Dict mapping parameter names to distribution specs
                - n_iterations: Number of simulation runs (default: 10000)
                - output_variables: List of variables to track (default: all)
                - confidence_levels: List of confidence levels for intervals (default: [0.95])

        Returns:
            Dictionary containing simulation results and statistics

        Raises:
            ValidationError: If request is invalid
        """
        try:
            # Extract parameters
            model = simulation_request.get('model')
            parameter_distributions = simulation_request.get('parameter_distributions', {})
            n_iterations = simulation_request.get('n_iterations', 10000)
            output_variables = simulation_request.get('output_variables')
            confidence_levels = simulation_request.get('confidence_levels', [0.95])

            if not model:
                raise ValidationError("model", model, "Model function or expression is required")

            if not parameter_distributions:
                raise ValidationError("parameter_distributions", parameter_distributions,
                                    "At least one parameter distribution is required")

            if n_iterations < 100:
                raise ValidationError("n_iterations", n_iterations,
                                    "Number of iterations must be at least 100")

            # Validate distributions
            self._validate_distributions(parameter_distributions)

            # Prepare model function
            model_func = self._prepare_model_function(model)

            # Run simulations
            results = self._run_simulations(model_func, parameter_distributions,
                                          n_iterations, output_variables)

            # Calculate statistics
            statistics = self._calculate_statistics(results, confidence_levels)

            return {
                "status": "completed",
                "n_iterations": n_iterations,
                "parameter_distributions": parameter_distributions,
                "results": results,
                "statistics": statistics,
                "metadata": {
                    "model_type": "function" if callable(model) else "expression",
                    "random_seed": self.random_seed
                }
            }

        except ValidationError:
            raise
        except Exception as e:
            raise ValidationError(
                "simulation_request",
                simulation_request,
                f"Monte Carlo simulation failed: {str(e)}"
            )

    def _validate_distributions(self, distributions: Dict[str, Any]) -> None:
        """Validate parameter distribution specifications."""
        supported_distributions = ['normal', 'uniform', 'triangular', 'beta',
                                 'gamma', 'exponential', 'lognormal']

        for param_name, dist_spec in distributions.items():
            if not isinstance(dist_spec, dict):
                raise ValidationError(f"parameter_distributions.{param_name}",
                                    dist_spec, "Distribution must be a dictionary")

            dist_type = dist_spec.get('type')
            if not dist_type:
                raise ValidationError(f"parameter_distributions.{param_name}",
                                    dist_spec, "Distribution type is required")

            if dist_type not in supported_distributions:
                raise ValidationError(f"parameter_distributions.{param_name}",
                                    dist_spec,
                                    f"Unsupported distribution type: {dist_type}. "
                                    f"Supported: {supported_distributions}")

            # Validate distribution parameters
            self._validate_distribution_params(dist_type, dist_spec)

    def _validate_distribution_params(self, dist_type: str, dist_spec: Dict[str, Any]) -> None:
        """Validate parameters for specific distribution type."""
        params = dist_spec.get('params', {})

        if dist_type == 'normal':
            if 'mean' not in params or 'std' not in params:
                raise ValidationError("distribution_params", params,
                                    "Normal distribution requires 'mean' and 'std' parameters")
        elif dist_type == 'uniform':
            if 'low' not in params or 'high' not in params:
                raise ValidationError("distribution_params", params,
                                    "Uniform distribution requires 'low' and 'high' parameters")
        elif dist_type == 'triangular':
            required = ['low', 'mode', 'high']
            for param in required:
                if param not in params:
                    raise ValidationError("distribution_params", params,
                                        f"Triangular distribution requires {required}")
        elif dist_type == 'beta':
            if 'a' not in params or 'b' not in params:
                raise ValidationError("distribution_params", params,
                                    "Beta distribution requires 'a' and 'b' parameters")
        elif dist_type == 'gamma':
            if 'shape' not in params or 'scale' not in params:
                raise ValidationError("distribution_params", params,
                                    "Gamma distribution requires 'shape' and 'scale' parameters")
        elif dist_type == 'exponential':
            if 'scale' not in params:
                raise ValidationError("distribution_params", params,
                                    "Exponential distribution requires 'scale' parameter")
        elif dist_type == 'lognormal':
            if 'mean' not in params or 'sigma' not in params:
                raise ValidationError("distribution_params", params,
                                    "Lognormal distribution requires 'mean' and 'sigma' parameters")

    def _prepare_model_function(self, model: Union[str, Callable]) -> Callable:
        """Prepare model function for execution."""
        if callable(model):
            return model
        elif isinstance(model, str):
            # Validate expression syntax first
            try:
                # Test compile the expression template
                test_expr = model
                # Replace with dummy values to test syntax using regex for word boundaries
                for var_name in ['a', 'b', 'c', 'x', 'y', 'z']:  # common test variables
                    test_expr = re.sub(r'\b' + re.escape(var_name) + r'\b', '1', test_expr)

                # Try to compile to check syntax
                compile(test_expr, '<string>', 'eval')
            except SyntaxError as e:
                raise ValidationError("model", model,
                                    f"Invalid expression syntax: {str(e)}")

            # For string expressions, create a simple evaluator
            def evaluate_expression(**kwargs):
                try:
                    # Safe evaluation with limited globals
                    safe_globals = {
                        'np': np,
                        'sin': np.sin,
                        'cos': np.cos,
                        'exp': np.exp,
                        'log': np.log,
                        'sqrt': np.sqrt,
                        'pi': np.pi,
                        'e': np.e
                    }
                    # Add parameters to locals
                    safe_locals = kwargs.copy()

                    # Replace variable names in expression using regex for word boundaries
                    expr = model
                    # Sort variable names by length (longest first) to avoid partial replacements
                    sorted_vars = sorted(kwargs.keys(), key=len, reverse=True)
                    for var_name in sorted_vars:
                        expr = re.sub(r'\b' + re.escape(var_name) + r'\b',
                                    f"safe_locals['{var_name}']", expr)

                    result = eval(expr, safe_globals, {'safe_locals': safe_locals})
                    return result
                except Exception as e:
                    raise ValidationError("model", model,
                                        f"Expression evaluation failed: {str(e)}")

            return evaluate_expression
        else:
            raise ValidationError("model", model,
                                "Model must be callable function or string expression")

    def _run_simulations(self, model_func: Callable, distributions: Dict[str, Any],
                        n_iterations: int, output_variables: Optional[List[str]]) -> List[Dict[str, Any]]:
        """Run Monte Carlo simulations."""
        results = []

        for i in range(n_iterations):
            # Generate parameter values
            params = {}
            for param_name, dist_spec in distributions.items():
                params[param_name] = self._sample_distribution(dist_spec)

            # Execute model
            try:
                if output_variables:
                    # Model returns multiple outputs
                    model_outputs = model_func(**params)
                    if isinstance(model_outputs, dict):
                        result = model_outputs
                    elif isinstance(model_outputs, (list, tuple)):
                        result = {f"output_{j}": val for j, val in enumerate(model_outputs)}
                    else:
                        result = {"output": model_outputs}
                else:
                    # Model returns single output
                    output = model_func(**params)
                    result = {"output": output} if not isinstance(output, dict) else output

                # Add input parameters for correlation analysis
                result.update(params)
                results.append(result)

            except Exception as e:
                # Log failed iteration but continue
                continue

        if not results:
            raise ValidationError("model", model_func,
                                "All model evaluations failed - check model implementation")

        return results

    def _sample_distribution(self, dist_spec: Dict[str, Any]) -> float:
        """Sample a value from specified distribution."""
        dist_type = dist_spec['type']
        params = dist_spec['params']

        if dist_type == 'normal':
            return np.random.normal(params['mean'], params['std'])
        elif dist_type == 'uniform':
            return np.random.uniform(params['low'], params['high'])
        elif dist_type == 'triangular':
            return np.random.triangular(params['low'], params['mode'], params['high'])
        elif dist_type == 'beta':
            return np.random.beta(params['a'], params['b'])
        elif dist_type == 'gamma':
            return np.random.gamma(params['shape'], params['scale'])
        elif dist_type == 'exponential':
            return np.random.exponential(params['scale'])
        elif dist_type == 'lognormal':
            return np.random.lognormal(params['mean'], params['sigma'])
        else:
            raise ValidationError("distribution_type", dist_type,
                                f"Unsupported distribution: {dist_type}")

    def _calculate_statistics(self, results: List[Dict[str, Any]],
                            confidence_levels: List[float]) -> Dict[str, Any]:
        """Calculate comprehensive statistics from simulation results."""
        if not results:
            return {}

        # Convert results to numpy arrays for efficient computation
        result_keys = list(results[0].keys())
        result_arrays = {}

        for key in result_keys:
            try:
                values = [r[key] for r in results if key in r and isinstance(r[key], (int, float))]
                if values:
                    result_arrays[key] = np.array(values)
            except:
                continue

        statistics = {}

        for var_name, values in result_arrays.items():
            var_stats = {
                "count": len(values),
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "variance": float(np.var(values)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
                "percentiles": {
                    "5th": float(np.percentile(values, 5)),
                    "25th": float(np.percentile(values, 25)),
                    "50th": float(np.percentile(values, 50)),  # median
                    "75th": float(np.percentile(values, 75)),
                    "95th": float(np.percentile(values, 95))
                }
            }

            # Confidence intervals
            confidence_intervals = {}
            for conf_level in confidence_levels:
                if len(values) > 1:
                    # Using t-distribution for small samples, normal for large
                    if len(values) < 30:
                        ci = stats.t.interval(conf_level, len(values)-1,
                                            loc=np.mean(values), scale=stats.sem(values))
                    else:
                        ci = stats.norm.interval(conf_level, loc=np.mean(values),
                                               scale=stats.sem(values))
                    confidence_intervals[f"{int(conf_level*100)}%"] = [float(ci[0]), float(ci[1])]

            var_stats["confidence_intervals"] = confidence_intervals

            # Risk metrics (Value at Risk and Conditional VaR)
            if len(values) > 100:
                var_stats["risk_metrics"] = self._calculate_risk_metrics(values)

            statistics[var_name] = var_stats

        return statistics

    def _calculate_risk_metrics(self, values: np.ndarray) -> Dict[str, float]:
        """Calculate risk metrics like VaR and CVaR."""
        sorted_values = np.sort(values)

        # Value at Risk (VaR) at 95% confidence
        var_95 = float(np.percentile(sorted_values, 5))  # 5th percentile for losses

        # Conditional Value at Risk (CVaR) at 95% confidence
        tail_values = sorted_values[sorted_values <= var_95]
        cvar_95 = float(np.mean(tail_values)) if len(tail_values) > 0 else var_95

        return {
            "var_95": var_95,  # 95% confidence VaR (5th percentile)
            "cvar_95": cvar_95,  # 95% confidence CVaR
            "skewness": float(stats.skew(values)),
            "kurtosis": float(stats.kurtosis(values))
        }