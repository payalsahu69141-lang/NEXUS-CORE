import pytest

from nexus_core.knowledge import Claim, KnowledgeGraph


def test_graph_retains_conflicting_claims_and_provenance():
    graph = KnowledgeGraph()
    graph.add(Claim("soil", "is", "wet", "sensor-A", 0.8, verified=True))
    graph.add(Claim("soil", "is", "dry", "sensor-B", 0.6, verified=False))
    conflicts = graph.contradictions_for("soil", "is")
    assert len(conflicts) == 1
    assert conflicts[0][0].source == "sensor-A"
    assert len(graph.verified_claims()) == 1


def test_claim_rejects_invalid_confidence():
    with pytest.raises(ValueError):
        Claim("x", "relates", "y", "source", 1.2)
