from pathlib import Path
import cv2


def adjust_contrast(
    image_path: str,
    alpha: float = 1.5,
    output_path: str = "outputs/12_contrast.png",
):
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Не удалось открыть изображение: {image_path}")

    contrasted = cv2.convertScaleAbs(image, alpha=alpha, beta=0.0)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output_path, contrasted)
    return contrasted


if __name__ == "__main__":
    adjust_contrast("input.jpg", alpha=1.5)