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


def detect_faces(image, face_cascade):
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
    return faces

def detect_eyes(frame, face_x, face_y, face_width, face_height, eye_cascade=None):
    glasses=cv2.imread("./src/assets/sunglasses.png", cv2.IMREAD_UNCHANGED)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    if eye_cascade is None:
        return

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
                frame,
                (face_x + eye_x, face_y + eye_y),
                (face_x + eye_x + eye_width, face_y + eye_y + eye_height),
                (0, 255, 0),
                2,
            )
        return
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

    return glasses, center_x, center_y, glasses_width