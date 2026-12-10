import argparse
from itertools import combinations
from pathlib import Path

import cv2


def load_cascade(path):
    cascade = cv2.CascadeClassifier(str(path))
    if cascade.empty():
        raise FileNotFoundError(f"Impossible de charger le classificateur : {path}")
    return cascade


def find_eye_pair(eye_boxes, face_x, face_y, face_width, face_height):
    centers = [
        (face_x + x + width // 2, face_y + y + height // 2)
        for x, y, width, height in eye_boxes
    ]
    pairs = [
        (first, second)
        for first, second in combinations(centers, 2)
        if abs(first[1] - second[1]) <= face_height * 0.2
        and abs(first[0] - second[0]) >= face_width * 0.2
    ]
    if not pairs:
        return None
    return max(pairs, key=lambda pair: abs(pair[0][0] - pair[1][0]))


def overlay_sunglasses(frame, glasses, center_x, center_y, target_width):
    source_height, source_width = glasses.shape[:2]
    target_height = max(1, round(target_width * source_height / source_width))
    interpolation = cv2.INTER_AREA if target_width < source_width else cv2.INTER_LINEAR
    resized = cv2.resize(glasses, (target_width, target_height), interpolation=interpolation)

    left = center_x - target_width // 2
    top = center_y - target_height // 2
    x1, y1 = max(0, left), max(0, top)
    x2 = min(frame.shape[1], left + target_width)
    y2 = min(frame.shape[0], top + target_height)
    if x1 >= x2 or y1 >= y2:
        return

    glasses_x1, glasses_y1 = x1 - left, y1 - top
    cropped = resized[
        glasses_y1 : glasses_y1 + y2 - y1,
        glasses_x1 : glasses_x1 + x2 - x1,
    ]
    foreground = cropped[:, :, :3].astype("float32")
    alpha = cropped[:, :, 3:4].astype("float32") / 255.0
    background = frame[y1:y2, x1:x2].astype("float32")
    frame[y1:y2, x1:x2] = (foreground * alpha + background * (1.0 - alpha)).astype(
        "uint8"
    )


def detect_faces(image, face_cascade, eye_cascade=None, glasses=None):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=4
    )

    for face_x, face_y, face_width, face_height in faces:
        cv2.rectangle(
            image,
            (face_x, face_y),
            (face_x + face_width, face_y + face_height),
            (255, 0, 255),
            2,
        )

        if eye_cascade is None:
            continue

        eye_region_height = int(face_height * 0.65)
        face_eyes = gray[
            face_y : face_y + eye_region_height,
            face_x : face_x + face_width,
        ]
        min_eye_size = max(10, face_width // 12)
        eye_boxes = eye_cascade.detectMultiScale(
            face_eyes,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=(min_eye_size, min_eye_size),
        )

        if glasses is None:
            for eye_x, eye_y, eye_width, eye_height in eye_boxes:
                cv2.rectangle(
                    image,
                    (face_x + eye_x, face_y + eye_y),
                    (face_x + eye_x + eye_width, face_y + eye_y + eye_height),
                    (0, 255, 0),
                    2,
                )
            continue

        eye_pair = find_eye_pair(
            eye_boxes, face_x, face_y, face_width, face_height
        )
        if eye_pair is None:
            center_x = face_x + face_width // 2
            center_y = face_y + int(face_height * 0.4)
            glasses_width = int(face_width * 0.9)
        else:
            first_eye, second_eye = eye_pair
            center_x = (first_eye[0] + second_eye[0]) // 2
            center_y = (first_eye[1] + second_eye[1]) // 2
            eye_distance = abs(first_eye[0] - second_eye[0])
            glasses_width = max(
                1,
                int(
                    min(
                        face_width * 0.95,
                        max(eye_distance * 2.3, face_width * 0.65),
                    )
                ),
            )
        overlay_sunglasses(image, glasses, center_x, center_y, glasses_width)

    return len(faces)


def show_image(image, face_cascade):
    face_count = detect_faces(image, face_cascade)
    print(f"{face_count} visage(s) détecté(s).")
    cv2.imshow("Detection de visages", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()