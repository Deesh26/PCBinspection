import cv2


def to_grayscale(img):
    if len(img.shape) == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def normalize_image(img):
    return cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)


def denoise_image(img, ksize=3):
    return cv2.GaussianBlur(img, (ksize, ksize), 0)


def preprocess_for_method1(img):
    gray = to_grayscale(img)
    norm = normalize_image(gray)
    blur = denoise_image(norm, ksize=3)
    return blur