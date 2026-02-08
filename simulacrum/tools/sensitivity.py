"""
Sensitivity analysis tool for model uncertainty and parameter importance.
"""

import numpy as np
import re
from typing import Dict, List, Any, Optional, Callable, Union
from scipy import stats
from ..validation.errors import ValidationError


class SensitivityAnalyzer:
    """
    Tool for sensitivity analysis and uncertainty quantification.

    Implements various methods for understanding how model outputs
    depend on input parameters, including Sobol indices and Morris screening.
    """

    def __init__(self, random_seed: Optional[int] = None):
        """
        Initialize sensitivity analyzer.

        Args:
            random_seed: Random seed for reproducibility
        """
        self.random_seed = random_seed
        if random_seed is not None:
            np.random.seed(random_seed)

    def analyze_sensitivity(self, sensitivity_request: Dict[str, Any]) -> Dict[str, Any]:
        """
        Perform sensitivity analysis on a model.

        Args:
            sensitivity_request: Dictionary containing analysis parameters with:
                - model: Function or expression to analyze
                - parameters: Dict mapping parameter names to their ranges/distributions
                - method: Analysis method ("sobol", "morris", "correlation", "tornado")
                - n_samples: Number of samples for Monte Carlo analysis
                - output_variable: Specific output to analyze (if model returns multiple)

        Returns:
            Dictionary containing sensitivity analysis results

        Raises:
            ValidationError: If request is invalid
        """
        try:
            model = sensitivity_request.get('model')
            parameters = sensitivity_request.get('parameters', {})
            method = sensitivity_request.get('method', 'correlation')
            n_samples = sensitivity_request.get('n_samples', 1000)
            output_variable = sensitivity_request.get('output_variable')

            if not model:
                raise ValidationError("model", model, "Model function or expression is required")

            if not parameters:
                raise ValidationError("parameters", parameters, "At least one parameter is required")

            if n_samples < 100:
                raise ValidationError("n_samples", n_samples, "Number of samples must be at least 100")

            # Prepare model function
            model_func = self._prepare_model_function(model)

            # Perform analysis based on method
            if method == 'sobol':
                result = self._sobol_sensitivity_analysis(model_func, parameters, n_samples, output_variable)
            elif method == 'morris':
                result = self._morris_screening(model_func, parameters, n_samples, output_variable)
            elif method == 'correlation':
                result = self._correlation_analysis(model_func, parameters, n_samples, output_variable)
            elif method == 'tornado':
                result = self._tornado_diagram(model_func, parameters, output_variable)
            else:
                raise ValidationError("method", method,
                                    f"Unsupported method: {method}. Use 'sobol', 'morris', 'correlation', or 'tornado'")

            return {
                "status": "completed",
                "method": method,
                "n_samples": n_samples,
                "parameters": list(parameters.keys()),
                "result": result,
                "metadata": {
                    "n_parameters": len(parameters),
                    "output_variable": output_variable
                }
            }

        except ValidationError:
            raise
        except Exception as e:
            raise ValidationError(
                "sensitivity_request",
                sensitivity_request,
                f"Sensitivity analysis failed: {str(e)}"
            )

    def _prepare_model_function(self, model: Union[str, Callable]) -> Callable:
        """Prepare model function for sensitivity analysis."""
        if callable(model):
            return model
        elif isinstance(model, str):
            def evaluate_expression(**kwargs):
                try:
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
                    safe_locals = kwargs.copy()

                    expr = model
                    for var_name in kwargs.keys():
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

    def _sobol_sensitivity_analysis(self, model_func: Callable, parameters: Dict[str, Any],
                                  n_samples: int, output_variable: Optional[str]) -> Dict[str, Any]:
        """Perform Sobol sensitivity analysis."""
        # Simplified Sobol analysis - full implementation would require SALib
        param_names = list(parameters.keys())
        n_params = len(param_names)

        # Generate parameter samples
        param_samples = self._generate_parameter_samples(parameters, n_samples)

        # Evaluate model for all samples
        outputs = []
        for sample in param_samples:
            result = model_func(**sample)
            if output_variable and isinstance(result, dict):
                outputs.append(result.get(output_variable, 0))
            elif isinstance(result, (int, float)):
                outputs.append(result)
            else:
                outputs.append(0)  # Default fallback

        outputs = np.array(outputs)

        # Calculate first-order effects using correlation
        correlations = {}
        for i, param_name in enumerate(param_names):
            param_values = [s[param_name] for s in param_samples]
            corr = np.corrcoef(param_values, outputs)[0, 1]
            correlations[param_name] = abs(corr)  # Use absolute correlation as proxy

        # Sort by importance
        sorted_params = sorted(correlations.items(), key=lambda x: x[1], reverse=True)

        return {
            "first_order_indices": dict(sorted_params),
            "total_indices": dict(sorted_params),  # Simplified
            "ranking": [{"parameter": p, "importance": i} for p, i in sorted_params],
            "note": "Simplified Sobol analysis using correlations"
        }

    def _morris_screening(self, model_func: Callable, parameters: Dict[str, Any],
                         n_samples: int, output_variable: Optional[str]) -> Dict[str, Any]:
        """Perform Morris screening for factor prioritization."""
        param_names = list(parameters.keys())
        n_params = len(param_names)

        # Morris method: elementary effects
        # Simplified implementation
        elementary_effects = {param: [] for param in param_names}

        # Generate trajectories
        for _ in range(min(n_samples // (n_params + 1), 100)):  # Limit trajectories
            # Start with random point
            current_point = {}
            for param_name, param_spec in parameters.items():
                if 'low' in param_spec and 'high' in param_spec:
                    current_point[param_name] = np.random.uniform(param_spec['low'], param_spec['high'])
                else:
                    current_point[param_name] = 0

            # Evaluate at starting point
            base_output = self._evaluate_model(model_func, current_point, output_variable)

            # Change one parameter at a time
            for param_name in param_names:
                # Create modified point
                modified_point = current_point.copy()
                if 'low' in param_spec and 'high' in param_spec:
                    delta = (param_spec['high'] - param_spec['low']) * 0.1  # Small change
                    modified_point[param_name] += delta
                    modified_point[param_name] = np.clip(modified_point[param_name],
                                                       param_spec['low'], param_spec['high'])
                else:
                    modified_point[param_name] += 0.1

                # Evaluate effect
                modified_output = self._evaluate_model(model_func, modified_point, output_variable)
                effect = abs(modified_output - base_output)
                elementary_effects[param_name].append(effect)

        # Calculate Morris indices
        mu = {}
        sigma = {}
        for param_name in param_names:
            if elementary_effects[param_name]:
                effects = np.array(elementary_effects[param_name])
                mu[param_name] = np.mean(effects)
                sigma[param_name] = np.std(effects)
            else:
                mu[param_name] = 0
                sigma[param_name] = 0

        # Create ranking
        ranking = []
        for param_name in param_names:
            ranking.append({
                "parameter": param_name,
                "mu": mu[param_name],
                "sigma": sigma[param_name]
            })

        return {
            "elementary_effects": elementary_effects,
            "mu": mu,
            "sigma": sigma,
            "ranking": sorted(ranking, key=lambda x: x['mu'], reverse=True)
        }

    def _correlation_analysis(self, model_func: Callable, parameters: Dict[str, Any],
                            n_samples: int, output_variable: Optional[str]) -> Dict[str, Any]:
        """Perform correlation-based sensitivity analysis."""
        param_names = list(parameters.keys())

        # Generate samples
        param_samples = self._generate_parameter_samples(parameters, n_samples)

        # Evaluate model
        outputs = []
        param_values = {param: [] for param in param_names}

        for sample in param_samples:
            result = model_func(**sample)
            output = self._extract_output(result, output_variable)
            outputs.append(output)

            for param_name in param_names:
                param_values[param_name].append(sample[param_name])

        # Calculate correlations
        correlations = {}
        for param_name in param_names:
            if len(outputs) > 1:
                corr = np.corrcoef(param_values[param_name], outputs)[0, 1]
                correlations[param_name] = abs(corr)
            else:
                correlations[param_name] = 0

        # Calculate partial correlations (simplified)
        partial_correlations = correlations.copy()  # Simplified implementation

        # Create tornado-like ranking
        ranking = sorted([
            {"parameter": param, "correlation": corr}
            for param, corr in correlations.items()
        ], key=lambda x: x['correlation'], reverse=True)

        return {
            "correlations": correlations,
            "partial_correlations": partial_correlations,
            "ranking": ranking
        }

    def _tornado_diagram(self, model_func: Callable, parameters: Dict[str, Any],
                        output_variable: Optional[str]) -> Dict[str, Any]:
        """Create tornado diagram data."""
        param_names = list(parameters.keys())
        tornado_data = []

        # Base case: use midpoint of ranges
        base_point = {}
        for param_name, param_spec in parameters.items():
            if 'low' in param_spec and 'high' in param_spec:
                base_point[param_name] = (param_spec['low'] + param_spec['high']) / 2
            else:
                base_point[param_name] = 0

        base_output = self._evaluate_model(model_func, base_point, output_variable)

        # Vary each parameter
        for param_name, param_spec in parameters.items():
            if 'low' in param_spec and 'high' in param_spec:
                # Low case
                low_point = base_point.copy()
                low_point[param_name] = param_spec['low']
                low_output = self._evaluate_model(model_func, low_point, output_variable)

                # High case
                high_point = base_point.copy()
                high_point[param_name] = param_spec['high']
                high_output = self._evaluate_model(model_func, high_point, output_variable)

                # Calculate swing
                swing = abs(high_output - low_output)

                tornado_data.append({
                    "parameter": param_name,
                    "low_value": param_spec['low'],
                    "high_value": param_spec['high'],
                    "low_output": low_output,
                    "high_output": high_output,
                    "swing": swing
                })
            else:
                tornado_data.append({
                    "parameter": param_name,
                    "error": "Range not specified for tornado analysis"
                })

        # Sort by swing
        valid_data = [d for d in tornado_data if 'swing' in d]
        sorted_data = sorted(valid_data, key=lambda x: x['swing'], reverse=True)

        return {
            "base_output": base_output,
            "tornado_data": sorted_data,
            "ranking": [{"parameter": d['parameter'], "swing": d['swing']} for d in sorted_data]
        }

    def _generate_parameter_samples(self, parameters: Dict[str, Any], n_samples: int) -> List[Dict[str, Any]]:
        """Generate parameter samples for sensitivity analysis."""
        samples = []

        for _ in range(n_samples):
            sample = {}
            for param_name, param_spec in parameters.items():
                if 'low' in param_spec and 'high' in param_spec:
                    sample[param_name] = np.random.uniform(param_spec['low'], param_spec['high'])
                elif 'mean' in param_spec and 'std' in param_spec:
                    sample[param_name] = np.random.normal(param_spec['mean'], param_spec['std'])
                else:
                    sample[param_name] = 0  # Default

            samples.append(sample)

        return samples

    def _evaluate_model(self, model_func: Callable, params: Dict[str, Any],
                       output_variable: Optional[str]) -> float:
        """Evaluate model and extract output."""
        result = model_func(**params)
        return self._extract_output(result, output_variable)

    def _extract_output(self, result: Any, output_variable: Optional[str]) -> float:
        """Extract numerical output from model result."""
        if output_variable and isinstance(result, dict):
            return float(result.get(output_variable, 0))
        elif isinstance(result, (int, float)):
            return float(result)
        else:
            return 0.0