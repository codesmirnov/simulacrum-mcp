"""
Format help tool - provides detailed format specifications and examples for all simulacrum tools.
"""

from typing import Dict, Any, List
import json


class FormatHelpProvider:
    """
    Provides detailed format specifications and examples for all simulacrum tools.
    """

    def __init__(self):
        self.format_specs = self._build_format_specs()

    def get_tool_formats(self, tool_name: str = None) -> Dict[str, Any]:
        """
        Get format specifications for tools.

        Args:
            tool_name: Specific tool name, or None for all tools

        Returns:
            Dictionary with format specifications and examples
        """
        if tool_name:
            if tool_name in self.format_specs:
                return {tool_name: self.format_specs[tool_name]}
            else:
                return {"error": f"Unknown tool: {tool_name}. Available tools: {list(self.format_specs.keys())}"}
        else:
            return self.format_specs

    def _build_format_specs(self) -> Dict[str, Any]:
        """Build comprehensive format specifications for all tools."""
        return {
            "simulate_dynamics": {
                "description": "Execute system dynamics simulation using differential equations",
                "input_format": {
                    "scenario_data": {
                        "type": "dict",
                        "required": True,
                        "fields": {
                            "name": {
                                "type": "string",
                                "required": True,
                                "description": "Scenario name (1-100 characters)",
                                "example": "Population Growth"
                            },
                            "description": {
                                "type": "string",
                                "required": False,
                                "description": "Optional scenario description (max 500 chars)",
                                "example": "Simple exponential growth model"
                            },
                            "variables": {
                                "type": "list",
                                "required": True,
                                "description": "List of variable definitions (minimum 1)",
                                "item_format": {
                                    "name": {"type": "string", "required": True, "description": "Variable name"},
                                    "initial_value": {"type": "number", "required": True, "description": "Starting value"},
                                    "min_value": {"type": "number", "required": False, "description": "Minimum allowed value"},
                                    "max_value": {"type": "number", "required": False, "description": "Maximum allowed value"},
                                    "description": {"type": "string", "required": False, "description": "Variable description"}
                                }
                            },
                            "equations": {
                                "type": "list",
                                "required": True,
                                "description": "List of equation definitions (minimum 1)",
                                "item_format": {
                                    "target_variable": {"type": "string", "required": True, "description": "Variable to update"},
                                    "expression": {"type": "string", "required": True, "description": "Mathematical expression"},
                                    "description": {"type": "string", "required": False, "description": "Equation description"}
                                }
                            },
                            "config": {
                                "type": "dict",
                                "required": False,
                                "description": "Simulation configuration",
                                "fields": {
                                    "time_steps": {"type": "integer", "required": False, "description": "Number of time steps", "default": 1000},
                                    "dt": {"type": "number", "required": False, "description": "Time step size", "default": 0.01}
                                }
                            }
                        }
                    }
                },
                "examples": [
                    {
                        "description": "Simple population growth",
                        "data": {
                            "name": "Population Growth",
                            "description": "Exponential population growth",
                            "variables": [
                                {"name": "population", "initial_value": 100, "description": "Population size"},
                                {"name": "time", "initial_value": 0, "description": "Time in years"}
                            ],
                            "equations": [
                                {"target_variable": "population", "expression": "population + population * 0.05", "description": "5% annual growth"},
                                {"target_variable": "time", "expression": "time + 1", "description": "Time increment"}
                            ],
                            "config": {"time_steps": 20, "dt": 1}
                        }
                    },
                    {
                        "description": "Predator-prey model (Lotka-Volterra)",
                        "data": {
                            "name": "Predator-Prey",
                            "description": "Classic Lotka-Volterra equations",
                            "variables": [
                                {"name": "prey", "initial_value": 100, "description": "Prey population"},
                                {"name": "predator", "initial_value": 10, "description": "Predator population"},
                                {"name": "time", "initial_value": 0, "description": "Time"}
                            ],
                            "equations": [
                                {"target_variable": "prey", "expression": "prey + 0.1 * prey - 0.02 * prey * predator", "description": "Prey growth minus predation"},
                                {"target_variable": "predator", "expression": "predator - 0.05 * predator + 0.01 * prey * predator", "description": "Predator death plus gains from prey"},
                                {"target_variable": "time", "expression": "time + 0.1", "description": "Time increment"}
                            ],
                            "config": {"time_steps": 500, "dt": 0.1}
                        }
                    }
                ]
            },

            "simulate_belief_dynamics": {
                "description": "Simulate belief evolution among agents through social interactions",
                "input_format": {
                    "type": "multiple_parameters",
                    "description": "This tool accepts multiple separate parameters, not a single object",
                    "parameters": {
                        "agents_data": {
                            "type": "list",
                            "required": True,
                            "description": "List of agent belief states",
                            "item_format": {
                                "agent_id": {"type": "string", "required": True, "description": "Unique agent identifier"},
                                "beliefs": {"type": "dict", "required": True, "description": "Topic -> confidence (0-1) mapping"}
                            }
                        },
                        "interactions": {
                            "type": "list",
                            "required": True,
                            "description": "List of interaction patterns between agents"
                        },
                        "time_steps": {
                            "type": "integer",
                            "required": False,
                            "description": "Number of time steps to simulate",
                            "default": 100
                        }
                    }
                },
                "examples": [
                    {
                        "description": "Two agents discussing politics",
                        "parameters": {
                            "agents_data": [
                                {"agent_id": "liberal", "beliefs": {"taxes": 0.2, "environment": 0.9}},
                                {"agent_id": "conservative", "beliefs": {"taxes": 0.8, "environment": 0.3}}
                            ],
                            "interactions": [
                                {"from": "liberal", "to": "conservative", "strength": 0.5, "topics": ["environment"]},
                                {"from": "conservative", "to": "liberal", "strength": 0.3, "topics": ["taxes"]}
                            ],
                            "time_steps": 10
                        }
                    }
                ]
            },

            "analyze_probability": {
                "description": "Perform probabilistic analysis and Bayesian reasoning",
                "input_format": {
                    "analysis_request": {
                        "type": "dict",
                        "required": True,
                        "fields": {
                            "analysis_type": {
                                "type": "string",
                                "required": True,
                                "description": "Type of analysis",
                                "options": ["bayesian_update", "hypothesis_test", "uncertainty_analysis"]
                            },
                            "prior": {
                                "type": "dict",
                                "required": False,
                                "description": "Prior probabilities for hypotheses"
                            },
                            "likelihood": {
                                "type": "dict",
                                "required": False,
                                "description": "Likelihood of observations given hypotheses"
                            },
                            "evidence": {
                                "type": "list",
                                "required": False,
                                "description": "List of evidence observations",
                                "item_format": {
                                    "hypothesis": {"type": "string", "description": "Target hypothesis"},
                                    "observation": {"type": "string", "description": "Observed event"},
                                    "strength": {"type": "number", "required": False, "description": "Evidence strength", "default": 1.0}
                                }
                            }
                        }
                    }
                },
                "examples": [
                    {
                        "description": "Bayesian belief update",
                        "data": {
                            "analysis_request": {
                                "analysis_type": "bayesian_update",
                                "prior": {"rain": 0.3, "no_rain": 0.7},
                                "likelihood": {
                                    "cloudy": {"rain": 0.8, "no_rain": 0.4},
                                    "sunny": {"rain": 0.1, "no_rain": 0.9}
                                },
                                "evidence": [{"hypothesis": "rain", "observation": "cloudy", "strength": 1.0}]
                            }
                        }
                    }
                ]
            },

            "vector_addition": {
                "description": "Perform 2D vector addition of concepts with strength weighting",
                "input_format": {
                    "type": "multiple_parameters",
                    "description": "This tool accepts multiple separate parameters, not a single object",
                    "parameters": {
                        "vectors": {
                            "type": "list",
                            "required": True,
                            "description": "List of 2D vectors with x, y coordinates and names",
                            "item_format": {
                                "name": {"type": "string", "required": True, "description": "Vector name"},
                                "x": {"type": "number", "required": True, "description": "X coordinate"},
                                "y": {"type": "number", "required": True, "description": "Y coordinate"}
                            }
                        },
                        "strengths": {
                            "type": "list",
                            "required": True,
                            "description": "List of strength values for each vector (same length as vectors)",
                            "item_format": {
                                "name": {"type": "string", "description": "Vector name (must match vector name)"},
                                "value": {"type": "number", "description": "Strength value (0-1)"}
                            }
                        },
                        "axis_names": {
                            "type": "dict",
                            "required": False,
                            "description": "Optional names for X and Y axes (default: None)",
                            "default": None
                        },
                        "normalize": {
                            "type": "boolean",
                            "required": False,
                            "description": "Whether to normalize the resultant vector to unit length",
                            "default": False
                        }
                    }
                },
                "examples": [
                    {
                        "description": "Combining economic and social policies",
                        "parameters": {
                            "vectors": [
                                {"name": "growth", "x": 1.0, "y": 0.5},
                                {"name": "equality", "x": 0.0, "y": 1.0},
                                {"name": "stability", "x": -0.5, "y": 0.8}
                            ],
                            "strengths": [{"name": "growth", "value": 0.8}, {"name": "equality", "value": 0.6}, {"name": "stability", "value": 0.4}],
                            "axis_names": {"x": "economic", "y": "social"},
                            "normalize": False
                        }
                    }
                ]
            },

            "analyze_chaos": {
                "description": "Analyze time series for chaotic behavior and black swan detection",
                "input_format": {
                    "time_series_data": {
                        "type": "dict",
                        "required": True,
                        "fields": {
                        "time_series": {
                            "type": "list",
                            "required": True,
                            "description": "List of numerical time series values (minimum 10 points)"
                        },
                            "name": {"type": "string", "required": False, "description": "Time series name"},
                            "description": {"type": "string", "required": False, "description": "Time series description"}
                        }
                    }
                },
                "examples": [
                    {
                        "description": "Stock price analysis",
                        "data": {
                            "time_series_data": {
                                "time_series": [100, 105, 98, 110, 95, 120, 85, 130, 75, 140],
                                "name": "Stock Prices",
                                "description": "Daily stock prices over 10 days"
                            }
                        }
                    }
                ]
            },

            "compare_scenarios": {
                "description": "Compare multiple simulation scenarios (A/B testing for reality)",
                "input_format": {
                    "scenarios_data": {
                        "type": "list",
                        "required": True,
                        "description": "List of complete scenario definitions to compare",
                        "min_items": 2,
                        "item_format": {
                            "name": {"type": "string", "required": True, "description": "Scenario name"},
                            "description": {"type": "string", "required": False, "description": "Scenario description"},
                            "variables": {"type": "list", "required": True, "description": "Variable definitions"},
                            "equations": {"type": "list", "required": True, "description": "Equation definitions"},
                            "config": {"type": "dict", "required": False, "description": "Simulation config"}
                        }
                    }
                },
                "examples": [
                    {
                        "description": "Compare different growth rates",
                        "data": {
                            "scenarios_data": [
                                {
                                    "name": "Conservative Growth",
                                    "variables": [{"name": "population", "initial_value": 100}],
                                    "equations": [{"target_variable": "population", "expression": "population * 1.02"}]
                                },
                                {
                                    "name": "Aggressive Growth",
                                    "variables": [{"name": "population", "initial_value": 100}],
                                    "equations": [{"target_variable": "population", "expression": "population * 1.05"}]
                                }
                            ]
                        }
                    }
                ]
            },

            "analyze_feedback_loops": {
                "description": "Analyze feedback loops in dynamic systems",
                "input_format": {
                    "scenario_data": {
                        "type": "dict",
                        "required": True,
                        "description": "Complete scenario definition for feedback loop analysis",
                        "fields": {
                            "name": {"type": "string", "required": True, "description": "Scenario name"},
                            "variables": {"type": "list", "required": True, "description": "Variable definitions"},
                            "equations": {"type": "list", "required": True, "description": "Equation definitions"}
                        }
                    }
                },
                "examples": [
                    {
                        "description": "Analyze population with carrying capacity",
                        "data": {
                            "scenario_data": {
                                "name": "Population with Limits",
                                "variables": [
                                    {"name": "population", "initial_value": 50, "max_value": 1000},
                                    {"name": "resources", "initial_value": 100}
                                ],
                                "equations": [
                                    {"target_variable": "population", "expression": "population + population * 0.1 * (1 - population/1000)", "description": "Logistic growth"},
                                    {"target_variable": "resources", "expression": "resources - population * 0.01", "description": "Resource consumption"}
                                ]
                            }
                        }
                    }
                ]
            },

            "analyze_game_theory_dynamics": {
                "description": "Analyze strategic interactions using game theory",
                "input_format": {
                    "game_definition": {
                        "type": "dict",
                        "required": True,
                        "description": "Complete game definition",
                        "fields": {
                            "name": {"type": "string", "required": False, "description": "Game name"},
                            "players": {
                                "type": "list",
                                "required": True,
                                "description": "List of player names",
                                "item_format": {"type": "string", "description": "Player name"}
                            },
                            "strategies": {
                                "type": "dict",
                                "required": True,
                                "description": "Dict mapping player names to their strategy lists"
                            },
                            "payoffs": {
                                "type": "dict",
                                "required": True,
                                "description": "Payoff matrix for all strategy combinations"
                            }
                        }
                    }
                },
                "examples": [
                    {
                        "description": "Prisoner's Dilemma",
                        "data": {
                            "game_definition": {
                                "name": "Prisoner's Dilemma",
                                "players": ["player1", "player2"],
                                "strategies": {
                                    "player1": ["cooperate", "defect"],
                                    "player2": ["cooperate", "defect"]
                                },
                                "payoffs": {
                                    "player1": {
                                        "cooperate": {"cooperate": 3, "defect": 0},
                                        "defect": {"cooperate": 5, "defect": 1}
                                    },
                                    "player2": {
                                        "cooperate": {"cooperate": 3, "defect": 5},
                                        "defect": {"cooperate": 0, "defect": 1}
                                    }
                                }
                            }
                        }
                    }
                ]
            },

            "multidimensional_vector_analysis": {
                "description": "Perform multidimensional vector analysis for complex concept relationships",
                "input_format": {
                    "type": "multiple_parameters",
                    "description": "This tool accepts multiple separate parameters, not a single object",
                    "parameters": {
                        "vectors": {
                            "type": "list",
                            "required": True,
                            "description": "List of vectors with components (name + dimensions)",
                            "item_format": {
                                "name": {"type": "string", "required": True, "description": "Vector name"},
                                "components": {"type": "dict", "required": True, "description": "Dimension -> value mapping"}
                            }
                        },
                        "strengths": {
                            "type": "list",
                            "required": True,
                            "description": "Strength values for each vector (0-1)",
                            "item_format": {
                                "name": {"type": "string", "description": "Vector name (must match vector name)"},
                                "value": {"type": "number", "description": "Strength value (0-1)"}
                            }
                        },
                        "normalize": {
                            "type": "boolean",
                            "required": False,
                            "description": "Whether to normalize the resultant vector",
                            "default": False
                        },
                        "top_dimensions": {
                            "type": "integer",
                            "required": False,
                            "description": "Number of top dimensions to display",
                            "default": 10
                        },
                        "projection_axes": {
                            "type": "list",
                            "required": False,
                            "description": "Optional 2-axis projection for visualization",
                            "default": None
                        }
                    }
                },
                "examples": [
                    {
                        "description": "Analyze political ideologies",
                        "parameters": {
                            "vectors": [
                                {"name": "Liberal", "components": {"economy": 0.3, "social": 0.9, "environment": 0.8}},
                                {"name": "Conservative", "components": {"economy": 0.8, "social": 0.2, "environment": 0.4}},
                                {"name": "Libertarian", "components": {"economy": 0.9, "social": 0.1, "environment": 0.6}}
                            ],
                            "strengths": [{"name": "Liberal", "value": 0.7}, {"name": "Conservative", "value": 0.8}, {"name": "Libertarian", "value": 0.5}],
                            "normalize": False,
                            "top_dimensions": 10
                        }
                    }
                ]
            }
        }