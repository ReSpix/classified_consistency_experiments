from dataclasses import dataclass
from typing import Any


FRONT_KEYWORDS = {
    "fender",
    "front-bumper",
    "front-door",
    "front-wheel",
    "front-window",
    "grille",
    "headlight",
    "hood",
    "windshield",
}

BACK_KEYWORDS = {
    "back-bumper",
    "back-door",
    "back-wheel",
    "back-window",
    "back-windshield",
    "quarter-panel",
    "tail-light",
    "trunk",
}


@dataclass
class OrientationResult:
    front: bool | None
    right: bool | None


def get_orientation(
    yolo_result: Any,
    confidence_threshold: float = 0.4,
) -> OrientationResult:
    boxes = yolo_result.boxes
    if boxes is None or len(boxes) == 0:
        return OrientationResult(front=None, right=None)

    xywh = boxes.xywh.cpu().numpy()
    confidences = boxes.conf.cpu().numpy()
    class_ids = boxes.cls.cpu().numpy().astype(int)

    front_x_coords: list[float] = []
    back_x_coords: list[float] = []
    front_classes: set[str] = set()
    back_classes: set[str] = set()

    for (x_center, _y_center, _width, _height), confidence, class_id in zip(
        xywh,
        confidences,
        class_ids,
    ):
        if confidence < confidence_threshold:
            continue

        class_name = str(yolo_result.names[class_id]).lower()
        if class_name in FRONT_KEYWORDS:
            front_classes.add(class_name)
            front_x_coords.append(float(x_center))
        elif class_name in BACK_KEYWORDS:
            back_classes.add(class_name)
            back_x_coords.append(float(x_center))

    if not front_x_coords and not back_x_coords:
        return OrientationResult(front=None, right=None)
    if not front_x_coords:
        return OrientationResult(front=False, right=None)
    if not back_x_coords:
        return OrientationResult(front=True, right=None)

    result = OrientationResult(front=None, right=None)
    if "windshield" in front_classes or "hood" in front_classes:
        result.front = True
    elif "back-windshield" in back_classes or "trunk" in back_classes:
        result.front = False

    average_front_x = sum(front_x_coords) / len(front_x_coords)
    average_back_x = sum(back_x_coords) / len(back_x_coords)
    result.right = average_back_x < average_front_x
    return result
