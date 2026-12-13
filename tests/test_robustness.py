import pytest
import torch

from nexus_core.adaptation import CandidateDecision
from nexus_core.adaptation_pipeline import CandidateBuildResult
from nexus_core.experience import Experience
from nexus_core.model import UELTransitionModel
from nexus_core.robustness import evaluate_robustness


def _records(prefix: str, count_per_action: int = 4) -> list[Experience]:
    records = []
    actions = ("WATER", "WAIT", "MORE_LIGHT", "LESS_LIGHT")
    for action in actions:
        for index in range(count_per_action):
            value = 30.0 + index
            state = (value, 50.0, 40.0)
            records.append(Experience(
                previous_state=state, action=action, predicted_state=state,
                observed_state=(value + 1.0, 50.0, 40.0),
                source="robustness-test", verified=True,
                episode_id=f"{prefix}-{action}-{index}",
            ))
    return records


def _candidate_result():
    torch.manual_seed(4)
    baseline = UELTransitionModel(hidden_dim=16)
    candidate = UELTransitionModel(hidden_dim=16)
    candidate.load_state_dict(baseline.state_dict())
    decision = CandidateDecision(
        eligible_for_staging=True, baseline_validation_mse=0.2,
        candidate_validation_mse=0.19, relative_improvement=0.05,
        verified_examples=20, reason="test fixture passed validation",
    )
    return CandidateBuildResult(
        candidate_model=candidate, baseline_model_snapshot=baseline,
        decision=decision, baseline_validation_mse=0.2,
        candidate_validation_mse=0.19, training_loss_history=(),
        training_examples=10, validation_examples=20,
        training_episode_ids=frozenset({"train-episode"}),
        validation_episode_ids=frozenset({"validation-episode"}),
    )


def test_identical_candidate_passes_held_out_robustness_gate():
    result = evaluate_robustness(_candidate_result(), _records("test"))
    assert result.passed
    assert set(result.per_action) == {"WATER", "WAIT", "MORE_LIGHT", "LESS_LIGHT"}
    assert "human review" in result.reason


def test_robustness_gate_rejects_test_episode_leakage():
    records = _records("test")
    records[0] = Experience(
        previous_state=(30, 50, 40), action="WATER",
        predicted_state=(30, 50, 40), observed_state=(31, 50, 40),
        episode_id="train-episode",
    )
    with pytest.raises(ValueError, match="disjoint"):
        evaluate_robustness(_candidate_result(), records)


def test_robustness_gate_requires_all_action_coverage():
    records = [item for item in _records("test") if item.action != "LESS_LIGHT"]
    report = evaluate_robustness(_candidate_result(), records)
    assert not report.passed
    assert "LESS_LIGHT" in report.reason


def test_robustness_gate_requires_validation_eligibility():
    result = _candidate_result()
    result = CandidateBuildResult(
        **{**result.__dict__, "decision": CandidateDecision(
            eligible_for_staging=False, baseline_validation_mse=0.2,
            candidate_validation_mse=0.3, relative_improvement=-0.5,
            verified_examples=20, reason="not eligible",
        )}
    )
    with pytest.raises(ValueError, match="validation gate"):
        evaluate_robustness(result, _records("test"))
