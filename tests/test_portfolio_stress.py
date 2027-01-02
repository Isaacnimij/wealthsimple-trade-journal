import pytest

from wsjournal.demo_data import sample_prices
from wsjournal.portfolio_stress import stress_scenarios, training_window_sensitivity


def test_stress_scenarios_apply_weighted_hypothetical_shocks():
    result = stress_scenarios(
        {"A": 0.25, "B": 0.75},
        {"broad decline": {"A": -0.10, "B": -0.20}},
    )
    assert result.loc["broad decline", "portfolio_return"] == pytest.approx(-0.175)


def test_stress_scenarios_reject_unknown_assets():
    with pytest.raises(ValueError, match="unknown assets"):
        stress_scenarios({"A": 1.0}, {"invalid": {"B": -0.1}})


def test_stress_scenarios_reject_non_numeric_values():
    with pytest.raises(ValueError, match="finite non-negative numbers"):
        stress_scenarios({"A": "1.0"}, {"flat": {"A": 0.0}})
    with pytest.raises(ValueError, match="finite numeric returns"):
        stress_scenarios({"A": 1.0}, {"invalid": {"A": "0.1"}})


def test_stress_scenarios_reject_empty_scenarios():
    with pytest.raises(ValueError, match="non-empty dictionary"):
        stress_scenarios({"A": 1.0}, {})


def test_training_window_sensitivity_returns_valid_weights():
    result = training_window_sensitivity(sample_prices(), fractions=(0.5, 0.7, 0.9))
    assert result.index.tolist() == ["50%", "70%", "90%"]
    assert (result >= 0).all().all()
    assert result.sum(axis=1).tolist() == pytest.approx([1.0, 1.0, 1.0])


def test_training_window_sensitivity_rejects_duplicate_fractions():
    with pytest.raises(ValueError, match="unique"):
        training_window_sensitivity(sample_prices(), fractions=(0.5, 0.5))
