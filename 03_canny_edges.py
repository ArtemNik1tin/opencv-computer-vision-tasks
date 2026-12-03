from pathlib import Path
import cv2


def find_canny_edges(
    image_path: str,
    output_path: str = "outputs/03_canny_edges.png",
    low_threshold: int = 100,
    high_threshold: int = 200,
):
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Не удалось открыть изображение: {image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), sigmaX=1.4)
    edges = cv2.Canny(blurred, low_threshold, high_threshold)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output_path, edges)
    return edges


if __name__ == "__main__":
    find_canny_edges("input.jpg")