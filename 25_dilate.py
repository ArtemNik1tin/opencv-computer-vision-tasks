from pathlib import Path
import cv2
import numpy as np


def dilate_image(
    image_path: str,
    ksize: tuple[int, int] = (5, 5),
    iterations: int = 1,
    output_path: str = "outputs/25_dilate.png",
):
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Не удалось открыть изображение: {image_path}")

    kernel = np.ones(ksize, dtype=np.uint8)
    dilated = cv2.dilate(image, kernel, iterations=iterations)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output_path, dilated)
    return dilated


if __name__ == "__main__":
    dilate_image("input.jpg")