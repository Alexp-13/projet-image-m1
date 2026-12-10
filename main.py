import cv2
import matplotlib.pyplot as plt
from matplotlib.widgets import CheckButtons, Slider

from projet.filter import Filter
from src.projet.face_detection import load_cascade, detect_faces

FACE_CASCADE_PATH = "./haarcascade_frontalface_alt.xml"
FACE_CASCADE = load_cascade(FACE_CASCADE_PATH)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

fig, ax = plt.subplots(num="Webcam Feed")
ax.set_axis_off()
filters = {
    "Binary threshold": Filter.binary_threshold,
    "Invert colors": Filter.inverse_colors,
}
filter_sliders = {
    "Binary threshold": dict(valmin=0, valmax=255, valinit=100, valstep=1),
}
slider_height = 0.06
fig.subplots_adjust(left=0.25, bottom=0.05 + slider_height * len(filter_sliders))
controls = CheckButtons(fig.add_axes([0.02, 0.40, 0.21, 0.2]), list(filters))
sliders = {}
for index, (label, options) in enumerate(filter_sliders.items()):
    slider_ax = fig.add_axes([0.25, 0.05 + index * slider_height, 0.65, 0.03])
    sliders[label] = Slider(ax=slider_ax, label=label, **options)

preview = None

try:
    while plt.fignum_exists(fig.number):
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        detect_faces(frame, FACE_CASCADE)

        for label in controls.get_checked_labels():
            if label in sliders:
                frame = filters[label](frame, sliders[label].val)
            else:
                frame = filters[label](frame)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        if preview is None:
            preview = ax.imshow(frame)
        else:
            preview.set_data(frame)
        plt.pause(0.001)
finally:
    cap.release()
    plt.close(fig)
