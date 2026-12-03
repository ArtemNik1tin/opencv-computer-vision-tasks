from pathlib import Path
import cv2


def to_grayscale(image_path: str, output_path: str = "outputs/04_gray.png"):
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Не удалось открыть изображение: {image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output_path, gray)
    return gray


if __name__ == "__main__":
    to_grayscale("input.jpg")