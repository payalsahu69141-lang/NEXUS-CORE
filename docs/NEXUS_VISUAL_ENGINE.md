# NEXUS Visual Engine (NVE) v1

## Purpose

NVE defines a renderer-independent, validated visual-explanation payload for the SS-NEXUS client. NEXUS-CORE can eventually produce structured explanations; SS-NEXUS can present them as diagrams, charts, timelines, and (in a later graphics milestone) 3D scenes.

## Implemented contract

`src/nexus_core/visualization.py` provides:

- `VisualExplanation`: top-level title, summary, visual kind, elements, connections, data, and narration steps.
- `VisualElement`: labelled visual object with optional normalized 2D coordinates and numeric value.
- `VisualConnection`: directed relationship between two known elements.
- `VisualDatum`: finite numeric chart point.
- `NarrationStep`: narration text synchronized with highlights and an optional focus element.
- `to_dict()` and `to_json()`: JSON-compatible serialization for a client renderer.

Supported visual kinds are `diagram`, `chart`, `timeline`, and `scene_3d`. The 3D kind is currently only a scene-description contract; it does not contain a mesh renderer, lighting system, animation engine, or GPU implementation.

## Validation and safety boundaries

- IDs must be unique and all connections/highlights must refer to existing elements.
- Coordinates are normalized to the 0–1 range.
- Numeric values must be finite.
- Payload counts and narration durations are bounded.
- This module creates descriptions only. It does not execute device actions, capture a screen, access sensors, or call Android APIs.
- A client must render labels as text (not executable markup), validate incoming payloads again, and request platform permissions before accessing device content.
- Narration is descriptive content; it must not be treated as authorization to execute an action.

## Next milestones

1. Add a small browser-based reference renderer for diagrams, charts, and narration-step highlighting.
2. Define the SS-NEXUS Android bridge contract and transport for visual payloads.
3. Add a 3D scene schema and a real client-side 3D renderer after the 2D contract is tested.
4. Synchronize speech playback with narration steps and focus changes.

## Current limitation

NVE v1 is a data contract and validation layer, not yet a visible holographic interface. A phone can display interactive diagrams and 3D graphics on its screen; free-floating holograms require separate compatible hardware.
