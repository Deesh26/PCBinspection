from pathlib import Path
import cv2
import pandas as pd
from tqdm import tqdm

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

# ---- output folders ----
base_out = Path("results/method1")
det_out = base_out / "detections"
gt_out = base_out / "ground_truth"
diff_out = base_out / "diff"
mask_out = base_out / "mask"
clean_out = base_out / "cleaned"
metrics_out = base_out / "metrics"

for folder in [det_out, gt_out, diff_out, mask_out, clean_out, metrics_out]:
    folder.mkdir(parents=True, exist_ok=True)

# ---- load samples ----
samples = get_all_deeppcb_samples(DATASET_ROOT)

# optional: only process first N for testing
MAX_SAMPLES = None
if MAX_SAMPLES is not None:
    samples = samples[:MAX_SAMPLES]

results = []

for sample in tqdm(samples, desc="Running Method 1"):
    sample_id = sample["sample_id"]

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

    # save outputs
    cv2.imwrite(str(det_out / f"{sample_id}_pred.jpg"), pred_vis)
    cv2.imwrite(str(gt_out / f"{sample_id}_gt.jpg"), gt_vis)
    cv2.imwrite(str(diff_out / f"{sample_id}_diff.jpg"), diff)
    cv2.imwrite(str(mask_out / f"{sample_id}_mask.jpg"), mask)
    cv2.imwrite(str(clean_out / f"{sample_id}_cleaned.jpg"), cleaned)

    results.append({
        "sample_id": sample_id,
        "gt_count": len(gt_boxes),
        "pred_count": len(pred_boxes),
        "decision": decision
    })

df = pd.DataFrame(results)
df.to_csv(metrics_out / "method1_summary.csv", index=False)

print("\nDone.")
print(df.head())
print("\nSaved CSV to:", metrics_out / "method1_summary.csv")
print("Average GT count:", df["gt_count"].mean())
print("Average predicted count:", df["pred_count"].mean())