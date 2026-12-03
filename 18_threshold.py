from pathlib import Path
import cv2


def binarize_image(
    image_path: str,
    thresh: int = 127,
    max_val: int = 255,
    output_path: str = "outputs/18_binary.png",
):
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Не удалось открыть изображение: {image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, thresh, max_val, cv2.THRESH_BINARY)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output_path, binary)
    return binary


if __name__ == "__main__":
    binarize_image("input.jpg")