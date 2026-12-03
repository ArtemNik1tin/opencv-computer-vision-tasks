from pathlib import Path
import cv2


def rotate_45(image_path: str, output_path: str = "outputs/08_rotate_45.png"):
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Не удалось открыть изображение: {image_path}")

    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle=45.0, scale=1.0)
    rotated = cv2.warpAffine(image, matrix, (w, h))

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output_path, rotated)
    return rotated


if __name__ == "__main__":
    rotate_45("input.jpg")