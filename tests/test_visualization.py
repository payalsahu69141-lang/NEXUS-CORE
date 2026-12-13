import json

import pytest

from nexus_core.visualization import (
    NarrationStep,
    VisualConnection,
    VisualDatum,
    VisualElement,
    VisualExplanation,
)


def test_diagram_payload_serializes_with_narration_and_connections():
    scene = VisualExplanation(
        explanation_id="architecture-1",
        title="NEXUS architecture",
        summary="A simple data flow.",
        visual_kind="diagram",
        elements=(
            VisualElement("voice", "Voice input", x=0.1, y=0.5),
            VisualElement("core", "NEXUS-CORE", kind="card", x=0.5, y=0.5),
        ),
        connections=(VisualConnection("voice", "core", "command"),),
        steps=(NarrationStep("step-1", "Voice input reaches the core.", ("voice", "core"), "core", 1200),),
    )

    payload = json.loads(scene.to_json())
    assert payload["visual_kind"] == "diagram"
    assert payload["connections"][0]["target_id"] == "core"
    assert payload["steps"][0]["focus_id"] == "core"


def test_chart_requires_numeric_data():
    with pytest.raises(ValueError, match="numeric data"):
        VisualExplanation("chart-1", "Metrics", "Summary", "chart")


def test_chart_accepts_finite_numeric_points():
    scene = VisualExplanation(
        "chart-1", "Prediction error", "Error by action", "chart",
        data=(VisualDatum("WATER", 0.12), VisualDatum("WAIT", 0.08)),
    )
    assert scene.to_dict()["data"][0]["value"] == pytest.approx(0.12)


def test_duplicate_element_ids_are_rejected():
    with pytest.raises(ValueError, match="unique"):
        VisualExplanation(
            "d", "Title", "Summary", "diagram",
            elements=(VisualElement("same", "One"), VisualElement("same", "Two")),
        )


def test_connections_must_reference_existing_elements():
    with pytest.raises(ValueError, match="existing elements"):
        VisualExplanation(
            "d", "Title", "Summary", "diagram",
            elements=(VisualElement("a", "A"),),
            connections=(VisualConnection("a", "missing"),),
        )


def test_narration_cannot_highlight_unknown_elements():
    with pytest.raises(ValueError, match="existing elements"):
        VisualExplanation(
            "d", "Title", "Summary", "diagram",
            elements=(VisualElement("a", "A"),),
            steps=(NarrationStep("s1", "Explain.", ("missing",)),),
        )


def test_normalized_coordinates_must_be_paired_and_bounded():
    with pytest.raises(ValueError, match="supplied together"):
        VisualElement("a", "A", x=0.5)
    with pytest.raises(ValueError, match="between 0 and 1"):
        VisualElement("a", "A", x=1.1, y=0.5)


def test_non_finite_chart_values_are_rejected():
    with pytest.raises(ValueError, match="finite"):
        VisualDatum("bad", float("nan"))


def test_timeline_requires_steps_and_step_duration_is_bounded():
    with pytest.raises(ValueError, match="narration steps"):
        VisualExplanation("t", "Timeline", "Summary", "timeline")
    with pytest.raises(ValueError, match="between 0 and 60000"):
        NarrationStep("s", "Narrate.", duration_ms=60_001)


def test_payload_size_is_bounded():
    elements = tuple(VisualElement(f"e{i}", f"Element {i}") for i in range(201))
    with pytest.raises(ValueError, match="at most 200"):
        VisualExplanation("large", "Large", "Summary", "diagram", elements=elements)
