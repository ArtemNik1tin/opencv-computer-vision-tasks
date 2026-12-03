from pathlib import Path
import cv2


def adjust_brightness(
    image_path: str,
    delta: int = 40,
    output_path: str = "outputs/11_brightness.png",
):
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Не удалось открыть изображение: {image_path}")

    bright = cv2.convertScaleAbs(image, alpha=1.0, beta=delta)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output_path, bright)
    return bright


if __name__ == "__main__":
    adjust_brightness("input.jpg", delta=40)