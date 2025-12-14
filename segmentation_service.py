import base64
import random
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np

from util import get_detections


# Paths to model assets
BASE_DIR = Path(__file__).resolve().parent
CFG_PATH = BASE_DIR / "models" / "mask_rcnn_inception" / "mask_rcnn_inception_v2_coco_2018_01_28.pbtxt"
WEIGHTS_PATH = BASE_DIR / "models" / "mask_rcnn_inception" / "frozen_inference_graph.pb"

# Keep single shared model instance
_MODEL = None


def _build_colors(num_classes: int = 90, seed: int = 42) -> Tuple[Tuple[int, int, int], ...]:
    """Create deterministic colors for each class id."""
    rng = random.Random(seed)
    return tuple((rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255)) for _ in range(num_classes))


_COLORS = _build_colors()


def load_model():
    """Load Mask R-CNN model once and reuse across requests."""
    global _MODEL
    if _MODEL is None:
        if not CFG_PATH.exists() or not WEIGHTS_PATH.exists():
            raise FileNotFoundError("Model files not found. Ensure weights and config are present in models/mask_rcnn_inception.")
        _MODEL = cv2.dnn.readNetFromTensorflow(str(WEIGHTS_PATH), str(CFG_PATH))
    return _MODEL


def _encode_image(image: np.ndarray, ext: str = ".png") -> str:
    """Encode image as base64 PNG string."""
    success, buffer = cv2.imencode(ext, image)
    if not success:
        raise ValueError("Failed to encode image.")
    return base64.b64encode(buffer.tobytes()).decode("utf-8")


def _decode_image_bytes(image_bytes: bytes) -> np.ndarray:
    """Convert raw bytes to OpenCV image."""
    if not image_bytes:
        raise ValueError("Empty image payload.")
    np_arr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Unable to decode image. Use PNG or JPEG.")
    return image


def segment_image_bytes(image_bytes: bytes, detection_threshold: float = 0.5) -> Dict[str, object]:
    """
    Run Mask R-CNN segmentation on raw image bytes.
    Returns base64-encoded original, color mask, overlay, and metadata.
    """
    image = _decode_image_bytes(image_bytes)
    net = load_model()

    height, width, _ = image.shape
    blob = cv2.dnn.blobFromImage(image)
    boxes, masks = get_detections(net, blob)

    color_mask = np.zeros((height, width, 3), dtype=np.uint8)
    detections = 0

    total_masks = min(masks.shape[0], boxes.shape[2])
    for j in range(total_masks):
        bbox = boxes[0, 0, j]
        class_id = int(bbox[1])
        score = float(bbox[2])

        if score < detection_threshold:
            continue

        x1 = max(int(bbox[3] * width), 0)
        y1 = max(int(bbox[4] * height), 0)
        x2 = min(int(bbox[5] * width), width)
        y2 = min(int(bbox[6] * height), height)

        if x2 <= x1 or y2 <= y1:
            continue

        class_mask = masks[j, class_id]
        class_mask = cv2.resize(class_mask, (x2 - x1, y2 - y1))
        _, class_mask = cv2.threshold(class_mask, 0.5, 1, cv2.THRESH_BINARY)

        color = _COLORS[class_id % len(_COLORS)]
        for c in range(3):
            segment_region = (class_mask * color[c]).astype(np.uint8)
            color_mask[y1:y2, x1:x2, c] = np.maximum(color_mask[y1:y2, x1:x2, c], segment_region)

        detections += 1

    overlay = cv2.addWeighted(color_mask, 0.6, image, 0.4, 0)

    return {
        "original": _encode_image(image),
        "mask": _encode_image(color_mask),
        "overlay": _encode_image(overlay),
        "detections": detections,
        "width": int(width),
        "height": int(height),
    }

