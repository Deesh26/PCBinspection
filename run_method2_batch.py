from pathlib import Path
import cv2
import pandas as pd
from tqdm import tqdm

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

# -----------------------------
# Output folders
# -----------------------------
base_out = Path("results/method2_1")
det_out = base_out / "detections"
gt_out = base_out / "ground_truth"
diff_out = base_out / "diff"
mask_out = base_out / "mask"
clean_out = base_out / "cleaned"
metrics_out = base_out / "metrics"

for folder in [det_out, gt_out, diff_out, mask_out, clean_out, metrics_out]:
    folder.mkdir(parents=True, exist_ok=True)

# -----------------------------
# Load samples
# -----------------------------
samples = get_all_deeppcb_samples(DATASET_ROOT)

results = []

for sample in tqdm(samples, desc="Running Method 2.1"):
    sample_id = sample["sample_id"]

    # Load images and labels
    template_img = load_image(sample["temp_path"])
    test_img = load_image(sample["test_path"])
    gt_boxes = parse_annotation_file(sample["label_path"])

    # Preprocess
    template_p = preprocess_for_method1(template_img)
    test_p = preprocess_for_method1(test_img)

    # Difference + threshold + cleanup
    diff = compute_difference(template_p, test_p)
    mask = threshold_difference_hybrid(diff, fixed_thresh=45)
    cleaned = clean_mask(mask, kernel_size=3, open_iter=2, close_iter=2)

    # Contour filtering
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

    # Remove nested boxes and merge close boxes
    filtered_boxes = remove_contained_boxes(filtered_boxes, margin=2)
    merged_boxes = merge_nearby_boxes(filtered_boxes, x_gap=6, y_gap=6)

    # Final decision
    decision = pass_fail_decision(merged_boxes)

    # Visual outputs
    pred_vis = draw_boxes(test_img, merged_boxes, color=(255, 0, 0))
    gt_vis = draw_ground_truth_boxes(test_img, gt_boxes)

    # Save files
    cv2.imwrite(str(det_out / f"{sample_id}_pred.jpg"), pred_vis)
    cv2.imwrite(str(gt_out / f"{sample_id}_gt.jpg"), gt_vis)
    cv2.imwrite(str(diff_out / f"{sample_id}_diff.jpg"), diff)
    cv2.imwrite(str(mask_out / f"{sample_id}_mask.jpg"), mask)
    cv2.imwrite(str(clean_out / f"{sample_id}_cleaned.jpg"), cleaned)

    # Store summary
    results.append({
        "sample_id": sample_id,
        "gt_count": len(gt_boxes),
        "filtered_pred_count": len(filtered_boxes),
        "merged_pred_count": len(merged_boxes),
        "decision": decision
    })

# -----------------------------
# Save summary CSV
# -----------------------------
df = pd.DataFrame(results)
csv_path = metrics_out / "method2_1_summary.csv"
df.to_csv(csv_path, index=False)

print("\nDone.")
print(df.head())
print("\nSaved CSV to:", csv_path)
print("Average GT count:", df["gt_count"].mean())
print("Average filtered predicted count:", df["filtered_pred_count"].mean())
print("Average merged predicted count:", df["merged_pred_count"].mean())