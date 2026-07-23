"""Domain errors mapped to HTTP responses in the API layer."""

from __future__ import annotations


class BackgroundRemovalError(Exception):
    """Base class for expected, client-reportable errors."""

    status_code = 500
    code = "internal_error"


class InvalidImageError(BackgroundRemovalError):
    status_code = 422
    code = "invalid_image"


class PayloadTooLargeError(BackgroundRemovalError):
    status_code = 413
    code = "payload_too_large"


class UnsupportedMediaTypeError(BackgroundRemovalError):
    status_code = 415
    code = "unsupported_media_type"


class ImageTooLargeError(BackgroundRemovalError):
    status_code = 422
    code = "image_too_large"


class BackendNotReadyError(BackgroundRemovalError):
    status_code = 503
    code = "backend_not_ready"


class QueueFullError(BackgroundRemovalError):
    status_code = 503
    code = "queue_full"


class InferenceTimeoutError(BackgroundRemovalError):
    status_code = 504
    code = "inference_timeout"
