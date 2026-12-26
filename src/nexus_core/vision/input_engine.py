"""Validated, privacy-preserving image ingestion for NEXUS SVB-01.

Accepts image bytes or a local file path from image, camera, or screen
adapters. Validates content without retaining or transmitting pixels.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Literal

try:
    from PIL import Image, UnidentifiedImageError
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "SVB image validation requires Pillow. Install with: "
        "python -m pip install -e '.[vision]'"
    ) from exc

InputKind = Literal["image", "camera", "screen"]
_ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}


class ImageValidationError(ValueError):
    """Raised when an image is invalid or exceeds configured safety limits."""


@dataclass(frozen=True)
class FrameInput:
    """Metadata for one validated frame; image pixels are not retained."""

    source: InputKind
    image_format: str
    width: int
    height: int
    byte_count: int
    sha256: str


def process_image(
    source: bytes | bytearray | str | Path,
    *,
    source_type: InputKind = "image",
    max_bytes: int = 12 * 1024 * 1024,
    max_pixels: int = 20_000_000,
) -> FrameInput:
    """Validate an image and return metadata without storing its contents.

    source may be encoded image bytes or a local file path. Camera and
    screen inputs must be supplied by a separate adapter after permission.
    """
    if source_type not in ("image", "camera", "screen"):
        raise ImageValidationError("source_type must be image, camera, or screen")
    if max_bytes <= 0 or max_pixels <= 0:
        raise ImageValidationError("size limits must be positive")

    try:
        if isinstance(source, (bytes, bytearray)):
            payload = bytes(source)
        elif isinstance(source, (str, Path)):
            path = Path(source)
            if not path.is_file():
                raise ImageValidationError("image path does not point to a file")
            if path.stat().st_size > max_bytes:
                raise ImageValidationError("image exceeds max_bytes")
            payload = path.read_bytes()
        else:
            raise ImageValidationError("source must be image bytes or a file path")
    except OSError as exc:
        raise ImageValidationError("unable to read image source") from exc

    if not payload:
        raise ImageValidationError("image is empty")
    if len(payload) > max_bytes:
        raise ImageValidationError("image exceeds max_bytes")

    try:
        with Image.open(BytesIO(payload)) as image:
            image_format = (image.format or "").upper()
            width, height = image.size
            if image_format not in _ALLOWED_FORMATS:
                raise ImageValidationError("only JPEG, PNG, and WEBP are supported")
            if width <= 0 or height <= 0:
                raise ImageValidationError("image dimensions are invalid")
            if width * height > max_pixels:
                raise ImageValidationError("image exceeds max_pixels")
            image.verify()
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ImageValidationError("file is not a valid supported image") from exc

    return FrameInput(
        source=source_type,
        image_format=image_format,
        width=width,
        height=height,
        byte_count=len(payload),
        sha256=sha256(payload).hexdigest(),
    )
