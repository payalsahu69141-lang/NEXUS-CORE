from io import BytesIO

import pytest
from PIL import Image

from nexus_core.vision import ImageValidationError, process_image


def make_png(width=16, height=12):
    buffer = BytesIO()
    Image.new("RGB", (width, height), "navy").save(buffer, format="PNG")
    return buffer.getvalue()


def test_process_image_returns_metadata_without_pixels():
    payload = make_png()
    result = process_image(payload)
    assert result.source == "image"
    assert result.image_format == "PNG"
    assert (result.width, result.height) == (16, 12)
    assert result.byte_count == len(payload)
    assert len(result.sha256) == 64
    assert not hasattr(result, "pixels")


@pytest.mark.parametrize("source_type", ["camera", "screen"])
def test_camera_and_screen_frames_use_same_validated_input(source_type):
    result = process_image(make_png(), source_type=source_type)
    assert result.source == source_type


def test_rejects_empty_and_non_image_payloads():
    with pytest.raises(ImageValidationError):
        process_image(b"")
    with pytest.raises(ImageValidationError):
        process_image(b"not an image")


def test_rejects_oversized_payload():
    with pytest.raises(ImageValidationError, match="max_bytes"):
        process_image(make_png(), max_bytes=4)


def test_rejects_excessive_pixel_dimensions():
    with pytest.raises(ImageValidationError, match="max_pixels"):
        process_image(make_png(100, 100), max_pixels=100)


def test_rejects_unknown_source_type():
    with pytest.raises(ImageValidationError, match="source_type"):
        process_image(make_png(), source_type="unknown")


def test_reads_image_from_path(tmp_path):
    path = tmp_path / "frame.png"
    path.write_bytes(make_png())
    result = process_image(path, source_type="camera")
    assert result.width == 16
    assert result.source == "camera"
