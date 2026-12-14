import cv2
import matplotlib.pyplot as plt
from matplotlib.widgets import CheckButtons, Slider

from projet.filter import Filter
from projet.smile_snow import SmileSnow

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

fig, ax = plt.subplots(num="Webcam Feed", figsize=(9, 7))
ax.set_axis_off()
filters = {
    "Visage": Filter.face_filter,
    "Lunettes de soleil" : Filter.overlay_sunglasses,
    "Binary threshold": Filter.binary_threshold,
    "Invert colors": Filter.inverse_colors,
    "To zero": Filter.to_zero,
    "Convolution": Filter.convolution_2d,
    "Erosion": Filter.erosion,
    "Dilation": Filter.dilation,
    "Opening": Filter.opening,
    "Closing": Filter.closing,
    "Image gradient - Laplacian": Filter.laplacian,
    "Canny edge detection": Filter.canny_edge_detection,
    "Sépia": Filter.sepia,
    "Crayon": Filter.pencil_sketch
}
filter_sliders = {
    "Binary threshold": dict(valmin=0, valmax=255, valinit=100, valstep=1),
    "To zero": dict(valmin=0, valmax=255, valinit=100, valstep=1),
    "Convolution": dict(valmin=1, valmax=25, valinit=5, valstep=2),
    "Erosion": dict(valmin=1, valmax=11, valinit=5, valstep=2),
    "Dilation": dict(valmin=1, valmax=11, valinit=5, valstep=2),
    "Opening": dict(valmin=1, valmax=11, valinit=5, valstep=2),
    "Closing": dict(valmin=1, valmax=11, valinit=5, valstep=2),
}
slider_height = 0.06
fig.subplots_adjust(left=0.29, bottom=0.05 + slider_height * len(filter_sliders))
snow_label = "Neige (sourire)"
controls = CheckButtons(fig.add_axes([0.02, 0.15, 0.25, 0.73]), [*filters, snow_label])
sliders = {}
for index, (label, options) in enumerate(filter_sliders.items()):
    slider_ax = fig.add_axes([0.48, 0.05 + index * slider_height, 0.42, 0.03])
    sliders[label] = Slider(ax=slider_ax, label=label, **options)

preview = None
snow = None

try:
    while plt.fignum_exists(fig.number):
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        active = controls.get_checked_labels()
        snow_face = None
        if snow_label in active:
            if snow is None:
                snow = SmileSnow()
            snow_face = snow.update(frame)
        elif snow is not None:
            snow.reset()

        for label in active:
            if label == snow_label:
                continue
            if label in sliders:
                frame = filters[label](frame, sliders[label].val)
            else:
                frame = filters[label](frame)
        if snow_face is not None:
            snow.draw(frame, snow_face)

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        if preview is None:
            preview = ax.imshow(frame)
        else:
            preview.set_data(frame)
        plt.pause(0.001)
finally:
    cap.release()
    plt.close(fig)
