import cv2
import os
from pathlib import Path

def prepare_document(image_path: str, output_path: str) -> None:
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Failed to open file: {image_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    thresh = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=15,
        C=8,
    )

    cv2.imwrite(output_path, thresh)
    print(f"The scanned document is saved in: {output_path}")

def create_pfp(
    image_path: str, output_path: str, rotation_angle: int | None = None
) -> None:
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Failed to open file: {image_path}")

    if rotation_angle == 90:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    elif rotation_angle == 270 or rotation_angle == -90:
        img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif rotation_angle == 180:
        img = cv2.rotate(img, cv2.ROTATE_180)
    else:
        h, w = img.shape[:2]
        if w > h:
            img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)

    h, w = img.shape[:2]
    min_side = min(h, w)

    start_x = (w - min_side) // 2
    start_y = (h - min_side) // 2

    cropped = img[start_y : start_y + min_side, start_x : start_x + min_side]

    pfp = cv2.resize(cropped, (250, 250), interpolation=cv2.INTER_AREA)

    cv2.imwrite(output_path, pfp)
    print(f"250x250 pfp saved in: {output_path}")


def validate_and_process_image(
    image_path: str, output_dir: str = "processed"
) -> bool:
    img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)

    if img is None:
        raise FileNotFoundError(f"Failed to open file: {image_path}")

    if len(img.shape) < 3 or img.shape[2] != 3:
        channels = 1 if len(img.shape) < 3 else img.shape[2]
        print(
            f"'{image_path}': expected 3 channels (RGB/BGR), found {channels}."
        )
        return False

    height, width, _ = img.shape

    if width < 800 or height < 600:
        print(
            f"'{image_path}': insufficient resolution ({width}x{height}). Minimum: 800x600."
        )
        return False

    os.makedirs(output_dir, exist_ok=True)

    filename = Path(image_path).name
    save_path = os.path.join(output_dir, filename)

    cv2.imwrite(save_path, img)
    print(
        f"Image '{filename}' ({width}x{height}, 3 channels) saved to '{save_path}'."
    )
    return True


prepare_document("./data/photo_doc.jpg", "./result/scanned_doc.png")
create_pfp("./data/sideways_portrait.jpg", "./result/pfp_250.jpg", rotation_angle=90)
validate_and_process_image("./data/sample_01.jpg")