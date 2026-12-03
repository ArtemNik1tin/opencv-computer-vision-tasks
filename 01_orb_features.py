from pathlib import Path
import cv2


def find_orb_keypoints(
    image_path: str,
    output_path: str = "outputs/01_orb_keypoints.png",
    max_features: int | None = None,
):
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Не удалось открыть изображение по пути: {image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(
        nfeatures=max_features if max_features is not None else 1_000_000,
        scaleFactor=1.2,
        nlevels=8,
        edgeThreshold=31,
        patchSize=31,
    )

    keypoints, descriptors = orb.detectAndCompute(gray, mask=None)

    result_image = cv2.drawKeypoints(
        image,
        keypoints,
        outImage=None,
        color=(0, 255, 0),
        flags=0,
    )

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output_path, result_image)
    return keypoints, descriptors


if __name__ == "__main__":
    find_orb_keypoints("input.jpg", output_path="outputs/01_orb_keypoints.png")