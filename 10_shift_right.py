from pathlib import Path
import cv2
import numpy as np


def shift_right(
    image_path: str,
    dx: float = 10.0,
    output_path: str = "outputs/10_shift_right.png",
):
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Не удалось открыть изображение: {image_path}")

    h, w = image.shape[:2]
    matrix = np.float32([[1.0, 0.0, dx], [0.0, 1.0, 0.0]])
    shifted = cv2.warpAffine(image, matrix, (w, h))

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output_path, shifted)
    return shifted


if __name__ == "__main__":
    shift_right("input.jpg", dx=10.0)