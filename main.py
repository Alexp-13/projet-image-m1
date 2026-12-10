import cv2
import matplotlib.pyplot as plt
from matplotlib.widgets import CheckButtons

from projet.filter import Filter
from src.projet.face_detection import load_cascade, detect_faces

FACE_CASCADE_PATH = "./haarcascade_frontalface_alt.xml"
FACE_CASCADE = load_cascade(FACE_CASCADE_PATH)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

fig, ax = plt.subplots(num="Webcam Feed")
fig.subplots_adjust(left=0.25)
ax.set_axis_off()
filters = {
    "Invert colors": Filter.inverse_colors,
}
controls = CheckButtons(fig.add_axes([0.02, 0.40, 0.21, 0.2]), list(filters))
preview = None

try:
    while plt.fignum_exists(fig.number):
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        detect_faces(frame, FACE_CASCADE)

        for label, filter_func in filters.items():
            if controls.get_status()[list(filters.keys()).index(label)]:
                frame = filter_func(frame)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        if preview is None:
            preview = ax.imshow(frame)
        else:
            preview.set_data(frame)
        plt.pause(0.001)
finally:
    cap.release()
    plt.close(fig)
