from io import BytesIO
from PIL import Image, UnidentifiedImageError


MAX_IMAGE_SIZE = 10 * 1024 * 1024  # 10 MB


def validate_image(image_bytes: bytes) -> Image.Image:
    """
    Validate an uploaded image and return it in RGB format.
    """

    if not image_bytes:
        raise ValueError("The uploaded file is empty.")

    if len(image_bytes) > MAX_IMAGE_SIZE:
        raise ValueError("Image size exceeds the 10 MB limit.")

    try:
        image = Image.open(BytesIO(image_bytes))
        image.verify()

        # Reopen the image because verify() invalidates the image object.
        image = Image.open(BytesIO(image_bytes))
        image.load()

        return image.convert("RGB")

    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise ValueError("Invalid or corrupted image file.")
