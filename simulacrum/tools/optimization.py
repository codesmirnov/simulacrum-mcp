"""
Optimization tool for mathematical programming and decision optimization.
"""

import numpy as np
from typing import Dict, List, Any, Optional, Callable, Union, Tuple
from scipy import optimize
from ..validation.errors import ValidationError


class Optimizer:
    """
    Tool for mathematical optimization and decision analysis.

    Supports linear programming, nonlinear optimization, and multi-objective
    optimization with various constraint types and algorithms.
    """

    def __init__(self, default_method: str = "SLSQP", max_iterations: int = 1000):
        """
        Initialize optimizer.

        Args:
            default_method: Default optimization method
            max_iterations: Maximum iterations for convergence
        """
        self.default_method = default_method
        self.max_iterations = max_iterations

    def optimize(self, optimization_request: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute optimization based on request type.

        Args:
            optimization_request: Dictionary containing optimization parameters with:
                - objective: Objective function or expression
                - variables: Variable definitions with bounds
                - constraints: List of constraint definitions
                - optimization_type: "linear", "nonlinear", "multi_objective"
                - method: Optimization algorithm (optional)
                - initial_guess: Starting point for nonlinear optimization

        Returns:
            Dictionary containing optimization results and metadata

        Raises:
            ValidationError: If request is invalid
        """
        try:
            # Extract parameters
            objective = optimization_request.get('objective')
            variables = optimization_request.get('variables', [])
            constraints = optimization_request.get('constraints', [])
            optimization_type = optimization_request.get('optimization_type', 'nonlinear')
            method = optimization_request.get('method', self.default_method)
            initial_guess = optimization_request.get('initial_guess')

            if not objective:
                raise ValidationError("objective", objective, "Objective function is required")

            if not variables:
                raise ValidationError("variables", variables, "At least one variable is required")

            # Validate optimization type
            supported_types = ['linear', 'nonlinear', 'multi_objective']
            if optimization_type not in supported_types:
                raise ValidationError("optimization_type", optimization_type,
                                    f"Unsupported optimization type: {optimization_type}. "
                                    f"Supported: {supported_types}")

            # Prepare optimization components
            bounds = self._prepare_bounds(variables)
            constraints_list = self._prepare_constraints(constraints, variables)

            # Execute optimization based on type
            if optimization_type == 'linear':
                obj_func = self._prepare_objective_function(objective)
                result = self._linear_optimization(obj_func, bounds, constraints_list)
            elif optimization_type == 'nonlinear':
                obj_func = self._prepare_objective_function(objective)
                if initial_guess is None:
                    # Use midpoint of bounds as initial guess
                    initial_guess = [(b[0] + b[1]) / 2 if b[0] is not None and b[1] is not None
                                   else 0 for b in bounds]
                result = self._nonlinear_optimization(obj_func, initial_guess, bounds, constraints_list, method)
            elif optimization_type == 'multi_objective':
                result = self._multi_objective_optimization(objective, variables, constraints_list)

            return {
                "status": "completed",
                "optimization_type": optimization_type,
                "method": method,
                "variables": variables,
                "result": result,
                "metadata": {
                    "n_variables": len(variables),
                    "n_constraints": len(constraints),
                    "objective_type": "function" if callable(objective) else "expression"
                }
            }

        except ValidationError:
            raise
        except Exception as e:
            raise ValidationError(
                "optimization_request",
                optimization_request,
                f"Optimization failed: {str(e)}"
            )

    def _prepare_objective_function(self, objective: Union[str, Callable]) -> Callable:
        """Prepare objective function for optimization."""
        if callable(objective):
            return objective
        elif isinstance(objective, str):
            # For string expressions, create a function
            def objective_function(x):
                try:
                    # Create variable mapping
                    var_dict = {f'x{i}': val for i, val in enumerate(x)}

                    # Safe evaluation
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

                    # Replace variable names
                    expr = objective
                    for var_name, value in var_dict.items():
                        expr = expr.replace(var_name, str(value))

                    result = eval(expr, safe_globals, {})
                    return float(result)
                except Exception as e:
                    raise ValidationError("objective", objective,
                                        f"Objective evaluation failed: {str(e)}")

            return objective_function
        else:
            raise ValidationError("objective", objective,
                                "Objective must be callable function or string expression")

    def _prepare_bounds(self, variables: List[Dict[str, Any]]) -> List[Tuple[Optional[float], Optional[float]]]:
        """Prepare bounds for variables."""
        bounds = []
        for var in variables:
            lower = var.get('lower_bound', None)
            upper = var.get('upper_bound', None)
            bounds.append((lower, upper))
        return bounds

    def _prepare_constraints(self, constraints: List[Dict[str, Any]],
                           variables: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Prepare constraints for optimization."""
        prepared_constraints = []

        for constraint in constraints:
            constraint_type = constraint.get('type')
            if constraint_type not in ['eq', 'ineq']:
                raise ValidationError("constraint_type", constraint_type,
                                    "Constraint type must be 'eq' (equality) or 'ineq' (inequality)")

            expression = constraint.get('expression')
            if not expression:
                raise ValidationError("constraint_expression", expression,
                                    "Constraint expression is required")

            # Create constraint function
            def constraint_function(x, expr=expression):
                var_dict = {f'x{i}': val for i, val in enumerate(x)}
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

                expr_copy = expr
                for var_name, value in var_dict.items():
                    expr_copy = expr_copy.replace(var_name, str(value))

                result = eval(expr_copy, safe_globals, {})
                return float(result)

            prepared_constraints.append({
                'type': constraint_type,
                'fun': constraint_function
            })

        return prepared_constraints

    def _linear_optimization(self, obj_func: Callable, bounds: List[Tuple],
                           constraints: List[Dict]) -> Dict[str, Any]:
        """Execute linear optimization."""
        # For now, fall back to nonlinear optimization since linear programming
        # requires more sophisticated constraint parsing
        # This is a placeholder - full linear programming would need symbolic math
        raise ValidationError("linear_optimization", "Not implemented",
                            "Linear optimization is not yet fully implemented. "
                            "Use nonlinear optimization instead.")

    def _extract_linear_constraints(self, constraints: List[Dict], n_vars: int) -> Tuple:
        """Extract linear constraints (simplified implementation)."""
        A_ub, b_ub, A_eq, b_eq = [], [], [], []

        for constraint in constraints:
            # This is a very simplified extraction - real implementation would need
            # symbolic math to properly extract linear coefficients
            # For now, we'll skip complex constraints
            pass

        return np.array(A_ub), np.array(b_ub), np.array(A_eq), np.array(b_eq)

    def _nonlinear_optimization(self, obj_func: Callable, initial_guess: List[float],
                              bounds: List[Tuple], constraints: List[Dict],
                              method: str) -> Dict[str, Any]:
        """Execute nonlinear optimization."""
        # Prepare scipy constraints format
        scipy_constraints = []
        for constraint in constraints:
            scipy_constraints.append(constraint)

        result = optimize.minimize(
            obj_func,
            initial_guess,
            method=method,
            bounds=bounds,
            constraints=scipy_constraints,
            options={'maxiter': self.max_iterations, 'disp': False}
        )

        return {
            "success": result.success,
            "optimal_value": float(result.fun),
            "optimal_solution": result.x.tolist(),
            "message": result.message,
            "n_iterations": getattr(result, 'nit', None),
            "n_function_evaluations": getattr(result, 'nfev', None),
            "method": method
        }

    def _multi_objective_optimization(self, objectives: List[Union[str, Callable]],
                                    variables: List[Dict], constraints: List[Dict]) -> Dict[str, Any]:
        """Execute multi-objective optimization using weighted sum approach."""
        if not isinstance(objectives, list) or len(objectives) < 2:
            raise ValidationError("objectives", objectives,
                                "Multi-objective optimization requires at least 2 objectives")

        # For simplicity, we'll use a basic approach with predefined weights
        # In a full implementation, this would use Pareto front algorithms
        weights = np.array([1.0 / len(objectives)] * len(objectives))

        def combined_objective(x):
            total = 0
            for i, obj in enumerate(objectives):
                if callable(obj):
                    total += weights[i] * obj(x)
                elif isinstance(obj, str):
                    # Evaluate string objective
                    var_dict = {f'x{j}': val for j, val in enumerate(x)}
                    safe_globals = {'np': np, 'sin': np.sin, 'cos': np.cos,
                                  'exp': np.exp, 'log': np.log, 'sqrt': np.sqrt}
                    expr = obj
                    for var_name, value in var_dict.items():
                        expr = expr.replace(var_name, str(value))
                    total += weights[i] * eval(expr, safe_globals, {})
            return total

        # Use nonlinear optimization for the combined objective
        n_vars = len(variables)
        bounds = self._prepare_bounds(variables)
        initial_guess = [(b[0] + b[1]) / 2 if b[0] is not None and b[1] is not None
                        else 0 for b in bounds]

        scipy_constraints = []
        for constraint in constraints:
            scipy_constraints.append(constraint)

        result = optimize.minimize(
            combined_objective,
            initial_guess,
            method='SLSQP',
            bounds=bounds,
            constraints=scipy_constraints,
            options={'maxiter': self.max_iterations, 'disp': False}
        )

        # Calculate individual objective values
        individual_values = []
        for obj in objectives:
            if callable(obj):
                individual_values.append(float(obj(result.x)))
            else:
                var_dict = {f'x{j}': val for j, val in enumerate(result.x)}
                safe_globals = {'np': np, 'sin': np.sin, 'cos': np.cos,
                              'exp': np.exp, 'log': np.log, 'sqrt': np.sqrt}
                expr = obj
                for var_name, value in var_dict.items():
                    expr = expr.replace(var_name, str(value))
                individual_values.append(float(eval(expr, safe_globals, {})))

        return {
            "success": result.success,
            "combined_optimal_value": float(result.fun),
            "individual_objective_values": individual_values,
            "optimal_solution": result.x.tolist(),
            "weights": weights.tolist(),
            "message": result.message,
            "n_iterations": result.nit,
            "method": "weighted_sum_SLSQP"
        }