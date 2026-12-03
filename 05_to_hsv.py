from pathlib import Path
import cv2


def to_hsv(image_path: str, output_path: str = "outputs/05_hsv.png"):
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Не удалось открыть изображение: {image_path}")

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output_path, hsv)
    return hsv


if __name__ == "__main__":
    to_hsv("input.jpg")