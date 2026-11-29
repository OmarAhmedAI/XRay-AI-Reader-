
from io import BytesIO

import pytest
from PIL import Image

from app.validation import validate_image


def create_test_image():
    """Create a small valid RGB image for testing."""
    image = Image.new("RGB", (100, 100), color="white")

    buffer = BytesIO()
    image.save(buffer, format="JPEG")

    return buffer.getvalue()


def test_valid_image():
    image_bytes = create_test_image()

    result = validate_image(image_bytes)

    assert isinstance(result, Image.Image)
    assert result.mode == "RGB"


def test_empty_image():
    with pytest.raises(ValueError, match="empty"):
        validate_image(b"")


def test_oversized_image():
    image_bytes = b"x" * (10 * 1024 * 1024 + 1)

    with pytest.raises(ValueError, match="10 MB"):
        validate_image(image_bytes)


def test_invalid_image():
    with pytest.raises(ValueError, match="Invalid or corrupted"):
        validate_image(b"This is not an image")
