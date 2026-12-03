from pathlib import Path
import cv2


def find_binary_contours(
    image_path: str,
    thresh: int = 127,
    output_path: str = "outputs/19_contours.png",
):
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Не удалось открыть изображение: {image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    vis = image.copy()
    cv2.drawContours(vis, contours, -1, (0, 255, 0), 2)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output_path, vis)
    return contours


if __name__ == "__main__":
    find_binary_contours("input.jpg")