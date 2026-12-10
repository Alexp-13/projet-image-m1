import cv2

class Filter:
    @staticmethod
    def inverse_colors(frame):
        return cv2.bitwise_not(frame)

    @staticmethod
    def face_filter(frame, faces):
        filter = cv2.imread("./src/assets/mask2.png", cv2.IMREAD_UNCHANGED)
        for (x, y, w, h) in faces:
            roi = frame[y:y+h, x:x+w]
            filter_resize = cv2.resize(filter, (w, h))
            filtre_bgr = filter_resize[:, :, :3]
            alpha = filter_resize[:, :, 3] / 255.0
            for c in range(3):
                roi[:, :, c] = (alpha * filtre_bgr[:, :, c]) + ((1 - alpha) * roi[:, :, c])
            frame[y:y+h, x:x+w] = roi