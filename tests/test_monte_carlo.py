"""
Tests for Monte Carlo simulation functionality.
"""

import pytest
import numpy as np
from simulacrum.tools.monte_carlo import MonteCarloSimulator
from simulacrum.validation.errors import ValidationError


class TestMonteCarloSimulator:
    """Test suite for Monte Carlo simulation."""

    @pytest.fixture
    def mc_simulator(self):
        """Create Monte Carlo simulator with fixed seed for reproducibility."""
        return MonteCarloSimulator(random_seed=42)

    @pytest.fixture
    def simple_model(self):
        """Simple linear model for testing."""
        def linear_model(a, b, x):
            return a * x + b
        return linear_model

    @pytest.fixture
    def sample_simulation_request(self, simple_model):
        """Sample simulation request for testing."""
        return {
            "model": simple_model,
            "parameter_distributions": {
                "a": {"type": "normal", "params": {"mean": 2.0, "std": 0.5}},
                "b": {"type": "uniform", "params": {"low": 0.0, "high": 5.0}},
                "x": {"type": "triangular", "params": {"low": 1.0, "mode": 5.0, "high": 10.0}}
            },
            "n_iterations": 1000,
            "confidence_levels": [0.95, 0.99]
        }

    def test_monte_carlo_simulator_initialization(self):
        """Test Monte Carlo simulator initialization."""
        simulator = MonteCarloSimulator()
        assert simulator is not None

        simulator_with_seed = MonteCarloSimulator(random_seed=123)
        assert simulator_with_seed.random_seed == 123

    def test_simulate_monte_carlo_simple_case(self, mc_simulator, sample_simulation_request):
        """Test basic Monte Carlo simulation."""
        result = mc_simulator.simulate_monte_carlo(sample_simulation_request)

        assert result["status"] == "completed"
        assert result["n_iterations"] == 1000
        assert "results" in result
        assert "statistics" in result
        assert len(result["results"]) > 0

        # Check that statistics contain expected keys
        stats = result["statistics"]
        assert "output" in stats
        output_stats = stats["output"]
        assert "mean" in output_stats
        assert "std" in output_stats
        assert "percentiles" in output_stats
        assert "confidence_intervals" in output_stats

    def test_simulate_monte_carlo_expression_model(self, mc_simulator):
        """Test Monte Carlo with string expression model."""
        request = {
            "model": "a * x + b",
            "parameter_distributions": {
                "a": {"type": "normal", "params": {"mean": 1.0, "std": 0.1}},
                "b": {"type": "uniform", "params": {"low": 0.0, "high": 1.0}},
                "x": {"type": "uniform", "params": {"low": 1.0, "high": 2.0}}
            },
            "n_iterations": 500
        }

        result = mc_simulator.simulate_monte_carlo(request)
        assert result["status"] == "completed"
        assert len(result["results"]) > 0

    def test_simulate_monte_carlo_multiple_outputs(self, mc_simulator):
        """Test Monte Carlo with multiple output variables."""
        def multi_output_model(a, b):
            return {
                "result1": a + b,
                "result2": a * b,
                "result3": a / (b + 1)
            }

        request = {
            "model": multi_output_model,
            "parameter_distributions": {
                "a": {"type": "uniform", "params": {"low": 1.0, "high": 3.0}},
                "b": {"type": "uniform", "params": {"low": 0.5, "high": 2.0}}
            },
            "n_iterations": 300,
            "output_variables": ["result1", "result2", "result3"]
        }

        result = mc_simulator.simulate_monte_carlo(request)
        stats = result["statistics"]

        assert "result1" in stats
        assert "result2" in stats
        assert "result3" in stats

    def test_simulate_monte_carlo_risk_metrics(self, mc_simulator):
        """Test risk metrics calculation."""
        # Model that can produce losses (negative values)
        def profit_model(revenue, cost):
            return revenue - cost

        request = {
            "model": profit_model,
            "parameter_distributions": {
                "revenue": {"type": "normal", "params": {"mean": 100.0, "std": 20.0}},
                "cost": {"type": "normal", "params": {"mean": 80.0, "std": 15.0}}
            },
            "n_iterations": 2000  # Need many iterations for risk metrics
        }

        result = mc_simulator.simulate_monte_carlo(request)
        output_stats = result["statistics"]["output"]

        # Risk metrics should be calculated for large samples
        assert "risk_metrics" in output_stats
        risk_metrics = output_stats["risk_metrics"]
        assert "var_95" in risk_metrics
        assert "cvar_95" in risk_metrics
        assert "skewness" in risk_metrics
        assert "kurtosis" in risk_metrics

    def test_invalid_model(self, mc_simulator):
        """Test error handling with invalid model."""
        request = {
            "model": None,
            "parameter_distributions": {"a": {"type": "normal", "params": {"mean": 1, "std": 1}}}
        }

        with pytest.raises(ValidationError):
            mc_simulator.simulate_monte_carlo(request)

    def test_invalid_distributions(self, mc_simulator, simple_model):
        """Test error handling with invalid distributions."""
        # Missing distributions
        request = {
            "model": simple_model,
            "parameter_distributions": {}
        }

        with pytest.raises(ValidationError):
            mc_simulator.simulate_monte_carlo(request)

    def test_invalid_distribution_type(self, mc_simulator, simple_model):
        """Test error handling with unsupported distribution type."""
        request = {
            "model": simple_model,
            "parameter_distributions": {
                "a": {"type": "invalid_dist", "params": {}}
            }
        }

        with pytest.raises(ValidationError):
            mc_simulator.simulate_monte_carlo(request)

    def test_invalid_distribution_params(self, mc_simulator, simple_model):
        """Test error handling with invalid distribution parameters."""
        # Normal distribution missing std
        request = {
            "model": simple_model,
            "parameter_distributions": {
                "a": {"type": "normal", "params": {"mean": 1.0}}  # missing std
            }
        }

        with pytest.raises(ValidationError):
            mc_simulator.simulate_monte_carlo(request)

    def test_insufficient_iterations(self, mc_simulator, simple_model):
        """Test error handling with too few iterations."""
        request = {
            "model": simple_model,
            "parameter_distributions": {
                "a": {"type": "normal", "params": {"mean": 1.0, "std": 1.0}}
            },
            "n_iterations": 50  # too few
        }

        with pytest.raises(ValidationError):
            mc_simulator.simulate_monte_carlo(request)

    def test_model_evaluation_failure(self, mc_simulator):
        """Test handling of model evaluation failures."""
        def failing_model(x):
            if x > 0.5:
                raise ValueError("Model failure")
            return x * 2

        request = {
            "model": failing_model,
            "parameter_distributions": {
                "x": {"type": "uniform", "params": {"low": 0.0, "high": 1.0}}
            },
            "n_iterations": 100
        }

        # Should still work if some evaluations succeed
        result = mc_simulator.simulate_monte_carlo(request)
        assert result["status"] == "completed"
        assert len(result["results"]) > 0

    def test_distribution_sampling(self, mc_simulator):
        """Test distribution sampling functions."""
        # Test normal distribution
        normal_spec = {"type": "normal", "params": {"mean": 5.0, "std": 2.0}}
        samples = [mc_simulator._sample_distribution(normal_spec) for _ in range(1000)]
        assert 4.0 < np.mean(samples) < 6.0
        assert 1.5 < np.std(samples) < 2.5

        # Test uniform distribution
        uniform_spec = {"type": "uniform", "params": {"low": 1.0, "high": 3.0}}
        samples = [mc_simulator._sample_distribution(uniform_spec) for _ in range(1000)]
        assert 1.8 < np.mean(samples) < 2.2
        assert np.min(samples) >= 1.0
        assert np.max(samples) <= 3.0

    def test_statistics_calculation(self, mc_simulator):
        """Test statistics calculation."""
        # Create fake results
        results = [
            {"output": 1.0, "param1": 0.1},
            {"output": 2.0, "param1": 0.2},
            {"output": 3.0, "param1": 0.3}
        ]

        stats = mc_simulator._calculate_statistics(results, [0.95])
        output_stats = stats["output"]

        assert output_stats["mean"] == 2.0
        assert output_stats["std"] == pytest.approx(0.816, abs=0.01)
        assert output_stats["min"] == 1.0
        assert output_stats["max"] == 3.0
        assert "95%" in output_stats["confidence_intervals"]

    def test_expression_evaluation(self, mc_simulator):
        """Test string expression evaluation."""
        expr_func = mc_simulator._prepare_model_function("a + b * c")

        result = expr_func(a=1, b=2, c=3)
        assert result == 7  # 1 + 2*3

        result = expr_func(a=5, b=0, c=10)
        assert result == 5  # 5 + 0*10

    def test_expression_evaluation_errors(self, mc_simulator):
        """Test string expression evaluation error handling."""
        # Invalid expression - should fail during function creation
        with pytest.raises(ValidationError):
            mc_simulator._prepare_model_function("invalid syntax +++")

        # Valid expression but runtime error
        expr_func = mc_simulator._prepare_model_function("a / b")  # division by zero possible
        result = expr_func(a=10, b=2)
        assert result == 5.0