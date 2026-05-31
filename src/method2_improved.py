import cv2
import numpy as np
import math


def compute_difference(template_img, test_img):
    return cv2.absdiff(template_img, test_img)


def threshold_difference_fixed(diff_img, thresh_value=45):
    _, binary = cv2.threshold(diff_img, thresh_value, 255, cv2.THRESH_BINARY)
    return binary


def threshold_difference_otsu(diff_img):
    blur = cv2.GaussianBlur(diff_img, (5, 5), 0)
    _, binary = cv2.threshold(
        blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return binary


def threshold_difference_hybrid(diff_img, fixed_thresh=45):
    fixed_mask = threshold_difference_fixed(diff_img, thresh_value=fixed_thresh)
    otsu_mask = threshold_difference_otsu(diff_img)
    hybrid = cv2.bitwise_and(fixed_mask, otsu_mask)
    return hybrid


def clean_mask(binary_mask, kernel_size=3, open_iter=2, close_iter=2):
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    opened = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel, iterations=open_iter)
    cleaned = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=close_iter)
    return cleaned


def contour_features(cnt):
    area = cv2.contourArea(cnt)
    perimeter = cv2.arcLength(cnt, True)
    x, y, w, h = cv2.boundingRect(cnt)

    rect_area = max(w * h, 1)
    aspect_ratio = w / h if h > 0 else 0
    extent = area / rect_area

    hull = cv2.convexHull(cnt)
    hull_area = cv2.contourArea(hull)
    solidity = area / hull_area if hull_area > 0 else 0

    circularity = 0
    if perimeter > 0:
        circularity = (4 * math.pi * area) / (perimeter * perimeter)

    return {
        "x": x,
        "y": y,
        "w": w,
        "h": h,
        "area": area,
        "perimeter": perimeter,
        "aspect_ratio": aspect_ratio,
        "extent": extent,
        "solidity": solidity,
        "circularity": circularity
    }


def filter_contours(mask,
                    min_area=35,
                    max_area=5000,
                    min_w=5,
                    min_h=5,
                    max_aspect_ratio=6.0,
                    min_extent=0.22,
                    min_solidity=0.35,
                    min_circularity=0.03):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    debug_features = []

    for cnt in contours:
        feat = contour_features(cnt)
        keep = True

        if feat["area"] < min_area or feat["area"] > max_area:
            keep = False
        if feat["w"] < min_w or feat["h"] < min_h:
            keep = False
        if feat["aspect_ratio"] > max_aspect_ratio or feat["aspect_ratio"] < 1 / max_aspect_ratio:
            keep = False
        if feat["extent"] < min_extent:
            keep = False
        if feat["solidity"] < min_solidity:
            keep = False
        if feat["circularity"] < min_circularity:
            keep = False

        feat["keep"] = keep
        debug_features.append(feat)

        if keep:
            boxes.append((feat["x"], feat["y"], feat["w"], feat["h"], feat["area"]))

    return boxes, debug_features


def remove_contained_boxes(boxes, margin=2):
    kept = []

    for i, (x1, y1, w1, h1, a1) in enumerate(boxes):
        X1, Y1, X2, Y2 = x1, y1, x1 + w1, y1 + h1
        contained = False

        for j, (x2, y2, w2, h2, a2) in enumerate(boxes):
            if i == j:
                continue

            A1, B1, A2, B2 = x2, y2, x2 + w2, y2 + h2

            if (X1 >= A1 - margin and Y1 >= B1 - margin and
                X2 <= A2 + margin and Y2 <= B2 + margin and
                a1 <= a2):
                contained = True
                break

        if not contained:
            kept.append((x1, y1, w1, h1, a1))

    return kept

def merge_nearby_boxes(boxes, x_gap=6, y_gap=6):
    if not boxes:
        return []

    rects = []
    for (x, y, w, h, area) in boxes:
        rects.append([x, y, x + w, y + h])

    merged = True
    while merged:
        merged = False
        new_rects = []
        used = [False] * len(rects)

        for i in range(len(rects)):
            if used[i]:
                continue

            x1, y1, x2, y2 = rects[i]

            for j in range(i + 1, len(rects)):
                if used[j]:
                    continue

                xx1, yy1, xx2, yy2 = rects[j]

                close_x = not (x2 + x_gap < xx1 or xx2 + x_gap < x1)
                close_y = not (y2 + y_gap < yy1 or yy2 + y_gap < y1)

                if close_x and close_y:
                    x1 = min(x1, xx1)
                    y1 = min(y1, yy1)
                    x2 = max(x2, xx2)
                    y2 = max(y2, yy2)
                    used[j] = True
                    merged = True

            used[i] = True
            new_rects.append([x1, y1, x2, y2])

        rects = new_rects

    merged_boxes = []
    for x1, y1, x2, y2 in rects:
        w = x2 - x1
        h = y2 - y1
        area = w * h
        merged_boxes.append((x1, y1, w, h, area))

    return merged_boxes


def pass_fail_decision(boxes):
    return "Fail" if len(boxes) > 0 else "Pass"


def draw_boxes(image, boxes, color=(255, 0, 0), thickness=2):
    vis = image.copy()
    for (x, y, w, h, area) in boxes:
        cv2.rectangle(vis, (x, y), (x + w, y + h), color, thickness)
    return vis