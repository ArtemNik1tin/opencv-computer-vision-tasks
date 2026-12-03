from pathlib import Path
import cv2
import numpy as np


def gamma_correction(
    image_path: str,
    gamma: float = 0.6,
    output_path: str = "outputs/13_gamma.png",
):
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Не удалось открыть изображение: {image_path}")

    inv_gamma = 1.0 / gamma
    table = np.array(
        [((i / 255.0) ** inv_gamma) * 255 for i in np.arange(256)],
        dtype=np.uint8,
    )
    corrected = cv2.LUT(image, table)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output_path, corrected)
    return corrected


if __name__ == "__main__":
    gamma_correction("input.jpg", gamma=0.6)