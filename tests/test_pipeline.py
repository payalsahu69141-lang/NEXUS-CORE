from datetime import datetime, timezone
import pytest
torch = pytest.importorskip("torch")

from nexus_core.contextual_reasoning import ContextualEvidence
from nexus_core.engine import UELCore
from nexus_core.experience import Experience
from nexus_core.knowledge import Claim
from nexus_core.model import UELTransitionModel
from nexus_core.pipeline import UELReasoningPipeline
from nexus_core.reasoning_verification import VerificationEvidence
from nexus_core.temporal_knowledge import TemporalClaim, TemporalKnowledgeBase


def _records(prefix, count):
    return [
        Experience(
            previous_state=(30.0+i, 50.0, 40.0), action="WAIT",
            predicted_state=(30.0+i, 50.0, 40.0),
            observed_state=(32.0+i, 50.0, 40.0),
            episode_id=f"{prefix}-{i}", source="pipeline-test", verified=True,
        ) for i in range(count)
    ]


def test_run_transition_connects_prediction_observation_memory_and_review():
    model=UELTransitionModel(hidden_dim=16); core=UELCore(model)
    pipeline=UELReasoningPipeline(core)
    before={k:v.detach().clone() for k,v in model.state_dict().items()}
    result=pipeline.run_transition((50,60,10),"WATER",(62,60,10.5),source="controlled-test")
    assert result.prediction.action=="WATER"
    assert result.observation.experience.observed_state==(62.0,60.0,10.5)
    assert len(core.memory)==1 and len(core.review_queue)==1
    assert all(torch.equal(v,before[k]) for k,v in model.state_dict().items())


def test_review_is_non_consuming_unless_explicitly_requested():
    pipeline=UELReasoningPipeline(UELCore(UELTransitionModel(hidden_dim=16)))
    pipeline.run_transition((50,60,10),"WAIT",(50,60,10))
    first=pipeline.next_review()
    assert first is not None and pipeline.next_review()==first
    assert pipeline.next_review(consume=True)==first
    assert pipeline.next_review() is None


def test_contextual_reasoning_uses_temporal_knowledge_and_context():
    now=datetime(2026,12,13,tzinfo=timezone.utc)
    record=TemporalClaim(
        "e1",Claim("road","condition","clear","sensor-a",0.9,True),
        datetime(2026,12,1,tzinfo=timezone.utc),
        datetime(2026,12,1,tzinfo=timezone.utc),
    )
    pipeline=UELReasoningPipeline(
        UELCore(UELTransitionModel(hidden_dim=16)),
        knowledge=TemporalKnowledgeBase([record]),
    )
    report=pipeline.reason(
        subject="road",relation="condition",as_of=now,context_tags=("rain",),
        evidence_contexts=(ContextualEvidence("e1",("rain",)),),
    )
    assert report.candidates[0].proposed_value=="clear"
    assert report.requires_review is False


def test_contextual_reasoning_requires_configured_knowledge_base():
    pipeline=UELReasoningPipeline(UELCore(UELTransitionModel(hidden_dim=16)))
    with pytest.raises(RuntimeError,match="TemporalKnowledgeBase"):
        pipeline.reason(subject="road",relation="condition",
                        as_of=datetime(2026,12,13,tzinfo=timezone.utc))


def test_hypothesis_verification_is_exposed_without_claiming_truth():
    report=UELReasoningPipeline.verify([
        VerificationEvidence("h","clear","clear","e1","source-a",True),
        VerificationEvidence("h","clear","clear","e2","source-b",True),
    ])
    assert report.results[0].status=="supported"


def test_candidate_build_does_not_replace_or_mutate_active_model():
    model=UELTransitionModel(hidden_dim=16)
    pipeline=UELReasoningPipeline(UELCore(model))
    before=[p.detach().clone() for p in model.parameters()]
    result=pipeline.build_candidate(_records("train",12),_records("validation",20),
                                     epochs=1,batch_size=4,seed=11)
    assert result.candidate_model is not model
    assert all(torch.equal(a,b) for a,b in zip(before,model.parameters()))
    assert pipeline.core.model is model
