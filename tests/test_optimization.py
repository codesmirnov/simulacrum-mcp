"""
Tests for optimization functionality.
"""

import pytest
import numpy as np
from simulacrum.tools.optimization import Optimizer
from simulacrum.validation.errors import ValidationError


class TestOptimizer:
    """Test suite for optimization."""

    @pytest.fixture
    def optimizer(self):
        """Create optimizer instance."""
        return Optimizer()

    @pytest.fixture
    def simple_quadratic_objective(self):
        """Simple quadratic objective function."""
        def objective(x):
            return (x[0] - 2)**2 + (x[1] - 3)**2
        return objective

    @pytest.fixture
    def linear_objective(self):
        """Linear objective function."""
        def objective(x):
            return 2*x[0] + 3*x[1]
        return objective

    @pytest.fixture
    def sample_nonlinear_request(self, simple_quadratic_objective):
        """Sample nonlinear optimization request."""
        return {
            "objective": simple_quadratic_objective,
            "variables": [
                {"name": "x1", "lower_bound": -10, "upper_bound": 10},
                {"name": "x2", "lower_bound": -10, "upper_bound": 10}
            ],
            "optimization_type": "nonlinear",
            "initial_guess": [0.0, 0.0]
        }

    def test_optimizer_initialization(self):
        """Test optimizer initialization."""
        optimizer = Optimizer()
        assert optimizer is not None
        assert optimizer.default_method == "SLSQP"

        custom_optimizer = Optimizer(default_method="COBYLA", max_iterations=500)
        assert custom_optimizer.default_method == "COBYLA"
        assert custom_optimizer.max_iterations == 500

    def test_nonlinear_optimization_simple(self, optimizer, sample_nonlinear_request):
        """Test basic nonlinear optimization."""
        result = optimizer.optimize(sample_nonlinear_request)

        assert result["status"] == "completed"
        assert result["optimization_type"] == "nonlinear"
        assert result["result"]["success"] is True
        assert "optimal_value" in result["result"]
        assert "optimal_solution" in result["result"]
        assert len(result["result"]["optimal_solution"]) == 2

        # Check that solution is close to (2, 3)
        solution = result["result"]["optimal_solution"]
        assert abs(solution[0] - 2.0) < 0.1
        assert abs(solution[1] - 3.0) < 0.1

    def test_nonlinear_optimization_expression(self, optimizer):
        """Test nonlinear optimization with string expression."""
        request = {
            "objective": "(x0 - 1)**2 + (x1 - 2)**2",
            "variables": [
                {"name": "x1", "lower_bound": -5, "upper_bound": 5},
                {"name": "x2", "lower_bound": -5, "upper_bound": 5}
            ],
            "optimization_type": "nonlinear",
            "initial_guess": [0.0, 0.0]
        }

        result = optimizer.optimize(request)
        assert result["status"] == "completed"
        assert result["result"]["success"] is True

        solution = result["result"]["optimal_solution"]
        assert abs(solution[0] - 1.0) < 0.1
        assert abs(solution[1] - 2.0) < 0.1

    def test_nonlinear_optimization_with_constraints(self, optimizer):
        """Test nonlinear optimization with constraints."""
        def objective(x):
            return x[0]**2 + x[1]**2

        request = {
            "objective": objective,
            "variables": [
                {"name": "x1", "lower_bound": -10, "upper_bound": 10},
                {"name": "x2", "lower_bound": -10, "upper_bound": 10}
            ],
            "constraints": [
                {"type": "ineq", "expression": "x0 + x1 - 1"},  # x0 + x1 >= 1
                {"type": "eq", "expression": "x0 - x1"}         # x0 = x1
            ],
            "optimization_type": "nonlinear",
            "initial_guess": [0.5, 0.5]
        }

        result = optimizer.optimize(request)
        assert result["status"] == "completed"
        assert result["result"]["success"] is True

        solution = result["result"]["optimal_solution"]
        # With constraints x0 = x1 and x0 + x1 >= 1, minimum should be at (0.5, 0.5)
        assert abs(solution[0] - solution[1]) < 0.1  # x0 ≈ x1
        assert solution[0] + solution[1] >= 0.9      # x0 + x1 ≈ 1

    def test_linear_optimization_simple(self, optimizer):
        """Test basic linear optimization."""
        # Linear optimization is not yet implemented
        def objective(x):
            return 2*x[0] + 3*x[1]

        request = {
            "objective": objective,
            "variables": [
                {"name": "x", "lower_bound": 0, "upper_bound": None},
                {"name": "y", "lower_bound": 0, "upper_bound": None}
            ],
            "constraints": [
                {"type": "ineq", "expression": "-(x0 + x1) + 10"}  # x + y <= 10
            ],
            "optimization_type": "linear"
        }

        with pytest.raises(ValidationError):
            optimizer.optimize(request)

    def test_multi_objective_optimization(self, optimizer):
        """Test multi-objective optimization."""
        objectives = [
            "x0**2 + x1**2",        # Minimize distance from origin
            "-(x0 + x1)"            # Maximize x + y
        ]

        request = {
            "objective": objectives,  # Should be list for multi-objective
            "variables": [
                {"name": "x1", "lower_bound": -2, "upper_bound": 2},
                {"name": "x2", "lower_bound": -2, "upper_bound": 2}
            ],
            "optimization_type": "multi_objective"
        }

        result = optimizer.optimize(request)
        assert result["status"] == "completed"
        assert "combined_optimal_value" in result["result"]
        assert "individual_objective_values" in result["result"]
        assert len(result["result"]["individual_objective_values"]) == 2

    def test_invalid_objective(self, optimizer):
        """Test error handling with invalid objective."""
        request = {
            "objective": None,
            "variables": [{"name": "x", "lower_bound": 0, "upper_bound": 1}]
        }

        with pytest.raises(ValidationError):
            optimizer.optimize(request)

    def test_invalid_variables(self, optimizer, simple_quadratic_objective):
        """Test error handling with invalid variables."""
        request = {
            "objective": simple_quadratic_objective,
            "variables": []
        }

        with pytest.raises(ValidationError):
            optimizer.optimize(request)

    def test_invalid_optimization_type(self, optimizer, simple_quadratic_objective):
        """Test error handling with invalid optimization type."""
        request = {
            "objective": simple_quadratic_objective,
            "variables": [{"name": "x", "lower_bound": 0, "upper_bound": 1}],
            "optimization_type": "invalid_type"
        }

        with pytest.raises(ValidationError):
            optimizer.optimize(request)

    def test_bounds_preparation(self, optimizer):
        """Test bounds preparation."""
        variables = [
            {"name": "x1", "lower_bound": -5, "upper_bound": 5},
            {"name": "x2", "lower_bound": None, "upper_bound": 10},
            {"name": "x3", "lower_bound": -1, "upper_bound": None}
        ]

        bounds = optimizer._prepare_bounds(variables)
        assert bounds[0] == (-5, 5)
        assert bounds[1] == (None, 10)
        assert bounds[2] == (-1, None)

    def test_constraint_preparation(self, optimizer):
        """Test constraint preparation."""
        variables = [{"name": "x"}, {"name": "y"}]
        constraints = [
            {"type": "eq", "expression": "x0 - x1"},
            {"type": "ineq", "expression": "x0 + x1 - 5"}
        ]

        prepared = optimizer._prepare_constraints(constraints, variables)
        assert len(prepared) == 2
        assert prepared[0]["type"] == "eq"
        assert prepared[1]["type"] == "ineq"
        assert callable(prepared[0]["fun"])
        assert callable(prepared[1]["fun"])

    def test_objective_function_preparation(self, optimizer):
        """Test objective function preparation."""
        # Test callable objective
        def func(x):
            return x[0] + x[1]
        prepared = optimizer._prepare_objective_function(func)
        assert callable(prepared)
        assert prepared([1, 2]) == 3

        # Test string objective
        prepared = optimizer._prepare_objective_function("x0**2 + x1**2")
        assert callable(prepared)
        assert prepared([1, 2]) == 5

    def test_optimization_with_different_methods(self, optimizer, simple_quadratic_objective):
        """Test optimization with different methods."""
        methods = ["SLSQP", "COBYLA", "L-BFGS-B"]

        for method in methods:
            request = {
                "objective": simple_quadratic_objective,
                "variables": [
                    {"name": "x1", "lower_bound": -10, "upper_bound": 10},
                    {"name": "x2", "lower_bound": -10, "upper_bound": 10}
                ],
                "optimization_type": "nonlinear",
                "method": method,
                "initial_guess": [0.0, 0.0]
            }

            result = optimizer.optimize(request)
            assert result["status"] == "completed"
            assert result["method"] == method

    def test_linear_optimization_failure_fallback(self, optimizer):
        """Test that nonlinear objective in linear optimization gives helpful error."""
        def nonlinear_obj(x):
            return x[0]**3 + x[1]**2  # Cubic term makes it nonlinear

        request = {
            "objective": nonlinear_obj,
            "variables": [
                {"name": "x", "lower_bound": 0, "upper_bound": 10},
                {"name": "y", "lower_bound": 0, "upper_bound": 10}
            ],
            "optimization_type": "linear"
        }

        with pytest.raises(ValidationError):
            optimizer.optimize(request)