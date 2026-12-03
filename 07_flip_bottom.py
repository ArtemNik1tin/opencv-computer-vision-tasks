from pathlib import Path
import cv2


def flip_bottom_border(image_path: str, output_path: str = "outputs/07_flip_bottom.png"):
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Не удалось открыть изображение: {image_path}")

    mirrored = cv2.flip(image, 0)
    combined = cv2.vconcat([image, mirrored])
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output_path, combined)
    return combined


if __name__ == "__main__":
    flip_bottom_border("input.jpg")