import cv2
import numpy as np


def compute_difference(template_img, test_img):
    return cv2.absdiff(template_img, test_img)


def threshold_difference(diff_img, thresh_value=25):
    _, binary = cv2.threshold(diff_img, thresh_value, 255, cv2.THRESH_BINARY)
    return binary


def clean_mask(binary_mask, kernel_size=3, open_iter=1, close_iter=1):
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    opened = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel, iterations=open_iter)
    cleaned = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=close_iter)
    return cleaned


def extract_bounding_boxes(mask, min_area=8):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area >= min_area:
            x, y, w, h = cv2.boundingRect(cnt)
            boxes.append((x, y, w, h, area))

    return boxes


def pass_fail_decision(boxes):
    return "Fail" if len(boxes) > 0 else "Pass"


def draw_boxes(image, boxes, color=(0, 0, 255), thickness=2):
    vis = image.copy()
    for (x, y, w, h, area) in boxes:
        cv2.rectangle(vis, (x, y), (x + w, y + h), color, thickness)
    return vis


def draw_ground_truth_boxes(image, gt_boxes, color=(0, 255, 0), thickness=2):
    vis = image.copy()
    for box in gt_boxes:
        cv2.rectangle(
            vis,
            (box["x1"], box["y1"]),
            (box["x2"], box["y2"]),
            color,
            thickness
        )
    return vis