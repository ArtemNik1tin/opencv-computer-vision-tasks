from pathlib import Path
import cv2
import numpy as np


def cool_white_balance(
    image_path: str,
    coolness: float = 1.15,
    warmth: float = 0.85,
    output_path: str = "outputs/16_cool.png",
):
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Не удалось открыть изображение: {image_path}")

    b, g, r = cv2.split(image.astype(np.float32))
    b = np.clip(b * coolness, 0, 255)
    g = np.clip(g * ((warmth + coolness) / 2.0), 0, 255)
    r = np.clip(r * warmth, 0, 255)

    cooled = cv2.merge([b, g, r]).astype(np.uint8)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output_path, cooled)
    return cooled


if __name__ == "__main__":
    cool_white_balance("input.jpg")