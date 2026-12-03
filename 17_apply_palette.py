from pathlib import Path
import cv2
import numpy as np


def apply_palette(
    image_path: str,
    palette_path: str | None = None,
    colormap: int = cv2.COLORMAP_JET,
    output_path: str = "outputs/17_palette.png",
):
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Не удалось открыть изображение: {image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    if palette_path is not None:
        palette_img = cv2.imread(palette_path, cv2.IMREAD_COLOR)
        if palette_img is None:
            raise FileNotFoundError(f"Не удалось открыть шаблон палитры: {palette_path}")
        lut = cv2.resize(palette_img, (256, 1), interpolation=cv2.INTER_LINEAR).reshape(256, 1, 3)
        mapped = cv2.LUT(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), lut)
    else:
        mapped = cv2.applyColorMap(gray, colormap)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output_path, mapped)
    return mapped


if __name__ == "__main__":
    apply_palette("input.jpg")