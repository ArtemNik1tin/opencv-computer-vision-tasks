from pathlib import Path
import cv2
import numpy as np


def warm_white_balance(
    image_path: str,
    warmth: float = 1.15,
    coolness: float = 0.85,
    output_path: str = "outputs/15_warm.png",
):
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Не удалось открыть изображение: {image_path}")

    b, g, r = cv2.split(image.astype(np.float32))
    b = np.clip(b * coolness, 0, 255)
    g = np.clip(g * ((warmth + coolness) / 2.0), 0, 255)
    r = np.clip(r * warmth, 0, 255)

    warmed = cv2.merge([b, g, r]).astype(np.uint8)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output_path, warmed)
    return warmed


if __name__ == "__main__":
    warm_white_balance("input.jpg")