from pathlib import Path
import cv2
import numpy as np


def erode_image(
    image_path: str,
    ksize: tuple[int, int] = (5, 5),
    iterations: int = 1,
    output_path: str = "outputs/24_erode.png",
):
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Не удалось открыть изображение: {image_path}")

    kernel = np.ones(ksize, dtype=np.uint8)
    eroded = cv2.erode(image, kernel, iterations=iterations)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output_path, eroded)
    return eroded


if __name__ == "__main__":
    erode_image("input.jpg")