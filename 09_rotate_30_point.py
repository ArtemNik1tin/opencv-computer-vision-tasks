from pathlib import Path
import cv2


def rotate_30_around_point(
    image_path: str,
    point: tuple[float, float] = (100.0, 100.0),
    output_path: str = "outputs/09_rotate_30_point.png",
):
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Не удалось открыть изображение: {image_path}")

    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D(point, angle=30.0, scale=1.0)
    rotated = cv2.warpAffine(image, matrix, (w, h))

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output_path, rotated)
    return rotated


if __name__ == "__main__":
    rotate_30_around_point("input.jpg", point=(100.0, 100.0))