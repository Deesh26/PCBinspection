import cv2
import matplotlib.pyplot as plt

from src.data_loader import get_all_deeppcb_samples, load_image, parse_annotation_file
from src.preprocess import preprocess_for_method1
from src.method1_baseline import draw_ground_truth_boxes
from src.method2_improved import (
    compute_difference,
    threshold_difference_hybrid,
    clean_mask,
    filter_contours,
    remove_contained_boxes,
    merge_nearby_boxes,
    pass_fail_decision,
    draw_boxes
)

DATASET_ROOT = r"C:\Users\Admin\Desktop\Machine Vision\Project\data\DeepPCB-master"

samples = get_all_deeppcb_samples(DATASET_ROOT)
sample = samples[0]

template_img = load_image(sample["temp_path"])
test_img = load_image(sample["test_path"])
gt_boxes = parse_annotation_file(sample["label_path"])

template_p = preprocess_for_method1(template_img)
test_p = preprocess_for_method1(test_img)

diff = compute_difference(template_p, test_p)
mask = threshold_difference_hybrid(diff, fixed_thresh=45)
cleaned = clean_mask(mask, kernel_size=3, open_iter=2, close_iter=2)

filtered_boxes, debug_features = filter_contours(
    cleaned,
    min_area=35,
    max_area=5000,
    min_w=5,
    min_h=5,
    max_aspect_ratio=6.0,
    min_extent=0.22,
    min_solidity=0.35,
    min_circularity=0.03
)

filtered_boxes = remove_contained_boxes(filtered_boxes, margin=2)
merged_boxes = merge_nearby_boxes(filtered_boxes, x_gap=6, y_gap=6)
decision = pass_fail_decision(merged_boxes)

pred_vis = draw_boxes(test_img, merged_boxes, color=(255, 0, 0))
gt_vis = draw_ground_truth_boxes(test_img, gt_boxes)

print("Sample ID:", sample["sample_id"])
print("GT defects:", len(gt_boxes))
print("Filtered predicted regions:", len(filtered_boxes))
print("Merged predicted regions:", len(merged_boxes))
print("Decision:", decision)
print("Merged boxes:", merged_boxes[:10])

plt.figure(figsize=(16, 10))

plt.subplot(2, 3, 1)
plt.imshow(cv2.cvtColor(template_img, cv2.COLOR_BGR2RGB))
plt.title("Template")
plt.axis("off")

plt.subplot(2, 3, 2)
plt.imshow(cv2.cvtColor(test_img, cv2.COLOR_BGR2RGB))
plt.title("Test")
plt.axis("off")

plt.subplot(2, 3, 3)
plt.imshow(diff, cmap="gray")
plt.title("Difference")
plt.axis("off")

plt.subplot(2, 3, 4)
plt.imshow(mask, cmap="gray")
plt.title("Hybrid Threshold Mask")
plt.axis("off")

plt.subplot(2, 3, 5)
plt.imshow(cleaned, cmap="gray")
plt.title("Cleaned Mask")
plt.axis("off")

plt.subplot(2, 3, 6)
plt.imshow(cv2.cvtColor(pred_vis, cv2.COLOR_BGR2RGB))
plt.title(f"Method 2.1 Predicted Boxes ({decision})")
plt.axis("off")

plt.tight_layout()
plt.show()

plt.figure(figsize=(6, 6))
plt.imshow(cv2.cvtColor(gt_vis, cv2.COLOR_BGR2RGB))
plt.title("Ground Truth Boxes")
plt.axis("off")
plt.show()