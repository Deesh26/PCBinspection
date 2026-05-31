import cv2
import matplotlib.pyplot as plt

from src.data_loader import get_all_deeppcb_samples, load_image, parse_annotation_file
from src.preprocess import preprocess_for_method1
from src.method1_baseline import (
    compute_difference,
    threshold_difference,
    clean_mask,
    extract_bounding_boxes,
    pass_fail_decision,
    draw_boxes,
    draw_ground_truth_boxes
)

DATASET_ROOT = r"C:\Users\Admin\Desktop\Machine Vision\Project\data\DeepPCB-master"

samples = get_all_deeppcb_samples(DATASET_ROOT)

# Try first sample
sample = samples[0]

template_img = load_image(sample["temp_path"])
test_img = load_image(sample["test_path"])
gt_boxes = parse_annotation_file(sample["label_path"])

template_p = preprocess_for_method1(template_img)
test_p = preprocess_for_method1(test_img)

diff = compute_difference(template_p, test_p)
mask = threshold_difference(diff, thresh_value=40)
cleaned = clean_mask(mask, kernel_size=3, open_iter=2, close_iter=2)
pred_boxes = extract_bounding_boxes(cleaned, min_area=30)
decision = pass_fail_decision(pred_boxes)

pred_vis = draw_boxes(test_img, pred_boxes)
gt_vis = draw_ground_truth_boxes(test_img, gt_boxes)

print("Sample ID:", sample["sample_id"])
print("GT defects:", len(gt_boxes))
print("Predicted regions:", len(pred_boxes))
print("Decision:", decision)
print("Predicted boxes:", pred_boxes[:10])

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
plt.title("Threshold Mask")
plt.axis("off")

plt.subplot(2, 3, 5)
plt.imshow(cleaned, cmap="gray")
plt.title("Cleaned Mask")
plt.axis("off")

plt.subplot(2, 3, 6)
plt.imshow(cv2.cvtColor(pred_vis, cv2.COLOR_BGR2RGB))
plt.title(f"Predicted Boxes ({decision})")
plt.axis("off")

plt.tight_layout()
plt.show()

plt.figure(figsize=(6, 6))
plt.imshow(cv2.cvtColor(gt_vis, cv2.COLOR_BGR2RGB))
plt.title("Ground Truth Boxes")
plt.axis("off")
plt.show()