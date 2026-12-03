from pathlib import Path
import cv2
import numpy as np


def edge_filters_sobel_laplacian(
    image_path: str,
    sobel_output: str = "outputs/20_sobel.png",
    laplacian_output: str = "outputs/20_laplacian.png",
):
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Не удалось открыть изображение: {image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel_mag = cv2.convertScaleAbs(np.hypot(sobel_x, sobel_y))

    laplacian = cv2.convertScaleAbs(cv2.Laplacian(gray, cv2.CV_64F, ksize=3))

    Path(sobel_output).parent.mkdir(parents=True, exist_ok=True)
    Path(laplacian_output).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(sobel_output, sobel_mag)
    cv2.imwrite(laplacian_output, laplacian)
    return sobel_mag, laplacian


if __name__ == "__main__":
    edge_filters_sobel_laplacian("input.jpg")