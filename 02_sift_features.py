from pathlib import Path
import cv2


def find_sift_keypoints(
    image_path: str,
    output_path: str = "outputs/02_sift_keypoints.png",
    n_features: int = 0,
    draw_rich: bool = False,
):
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Не удалось открыть изображение по пути: {image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create(
        nfeatures=n_features,
        nOctaveLayers=3,
        contrastThreshold=0.04,
        edgeThreshold=10,
        sigma=1.6,
    )

    keypoints, descriptors = sift.detectAndCompute(gray, mask=None)

    flags = (
        cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
        if draw_rich
        else 0
    )
    result_image = cv2.drawKeypoints(
        image,
        keypoints,
        outImage=None,
        color=(0, 200, 255),
        flags=flags,
    )

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output_path, result_image)
    return keypoints, descriptors


if __name__ == "__main__":
    find_sift_keypoints("input.jpg", output_path="outputs/02_sift_keypoints.png", draw_rich=False)