from pathlib import Path
import cv2
import numpy as np


def fft_high_pass(
    image_path: str,
    radius: int = 30,
    output_path: str = "outputs/22_fft_high_pass.png",
):
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Не удалось открыть изображение: {image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    cy, cx = h // 2, w // 2

    dft = np.fft.fft2(gray)
    dft_shift = np.fft.fftshift(dft)

    y, x = np.ogrid[:h, :w]
    mask = ((x - cx) ** 2 + (y - cy) ** 2) >= radius ** 2

    filtered_shift = dft_shift * mask
    filtered = np.fft.ifft2(np.fft.ifftshift(filtered_shift))
    result = cv2.normalize(np.abs(filtered), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output_path, result)
    return result


if __name__ == "__main__":
    fft_high_pass("input.jpg")