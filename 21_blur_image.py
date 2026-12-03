from pathlib import Path
import cv2


def blur_image(
    image_path: str,
    ksize: tuple[int, int] = (7, 7),
    sigma: float = 2.0,
    output_path: str = "outputs/21_blur.png",
):
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Не удалось открыть изображение: {image_path}")

    blurred = cv2.GaussianBlur(image, ksize, sigmaX=sigma)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output_path, blurred)
    return blurred


if __name__ == "__main__":
    blur_image("input.jpg")