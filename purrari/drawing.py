"""Draw the model's detections on a frame."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import theme
from .detector import Detection


@lru_cache(maxsize=16)
def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """A bold label font. DejaVu Sans ships with matplotlib, so it is always there."""
    try:
        import matplotlib

        path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf"
        return ImageFont.truetype(str(path), size)
    except OSError:
        return ImageFont.load_default()


def fit_scale(image_size: tuple[int, int], target_size: tuple[int, int]) -> float:
    """Scale factor that fits the image inside the target area without distortion."""
    width, height = image_size
    target_width, target_height = target_size
    if width <= 0 or height <= 0:
        return 1.0
    return max(0.01, min(target_width / width, target_height / height))


def _tag(draw: ImageDraw.ImageDraw, text: str, x: float, y: float, color: str, font, limits: tuple[int, int]) -> None:
    """A filled label with text, placed above the point (x, y) and kept on screen."""
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    width, height = right - left + 12, bottom - top + 8
    x = min(max(0, x), max(0, limits[0] - width))
    y = y - height if y - height >= 0 else y  # no room above: put it inside the box
    y = min(y, max(0, limits[1] - height))  # and never below the picture
    draw.rounded_rectangle((x, y, x + width, y + height), radius=4, fill=color)
    draw.text((x + 6 - left, y + 4 - top), text, font=font, fill=theme.text_on(color))


def render(
    frame_bgr: np.ndarray,
    detections: list[Detection],
    target_size: tuple[int, int] | None = None,
    n_classes: int = 0,
    true_faces: list[tuple[str, tuple[float, float, float, float]]] | None = None,
) -> Image.Image:
    """Return the frame as an RGB image with a box and an emotion label per face.

    With `target_size` the frame is first scaled to fit that area, so the labels are
    drawn at screen resolution and stay sharp. `true_faces` adds the labeled faces of
    a test image as white outlines (used by the Evaluation tab).
    """
    height, width = frame_bgr.shape[:2]
    scale = fit_scale((width, height), target_size) if target_size else 1.0
    if scale != 1.0:
        new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        frame_bgr = cv2.resize(frame_bgr, new_size, interpolation=interpolation)

    image = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    shortest = min(image.size)
    if target_size:  # on screen: keep labels readable but modest at the screen's scale
        line = max(2, round(2 * theme.SCALE), min(round(4 * theme.SCALE), round(shortest / 220)))
        font = _font(round(max(12 * theme.SCALE, min(20 * theme.SCALE, shortest / 30))))
    else:  # saved at full size: scale the labels with the picture
        line = max(2, round(shortest / 220))
        font = _font(max(12, round(shortest / 30)))

    for name, box in true_faces or []:
        x1, y1, x2, y2 = (v * scale for v in box)
        draw.rectangle((x1, y1, x2, y2), outline=theme.ON_FILL, width=line + 1)
        _tag(draw, f"True: {theme.display_name(name)}", x1, y2 + font.size + 10, theme.ON_FILL, font, image.size)

    for det in sorted(detections, key=lambda d: d.confidence):  # most confident drawn last, on top
        color = theme.color_for(det.label, det.class_id, n_classes)
        x1, y1, x2, y2 = (v * scale for v in det.box)
        draw.rectangle((x1, y1, x2, y2), outline=color, width=line)
        _tag(draw, f"{theme.display_name(det.label)} {det.confidence:.0%}", x1, y1, color, font, image.size)
    return image
