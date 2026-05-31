from pathlib import Path
import pandas as pd
from ultralytics import YOLO

from src.data_loader import get_all_deeppcb_samples, parse_annotation_file

DATASET_ROOT = Path(r"C:\Users\Admin\Desktop\Machine Vision\Project\data\DeepPCB-master")
MODEL_PATH = Path(r"C:\Users\Admin\Desktop\Machine Vision\Project\runs\detect\runs_deeppcb\yolo11m_deeppcb2\weights\best.pt")

OUTPUT_DIR = Path("evaluation_results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    samples = get_all_deeppcb_samples(DATASET_ROOT)
    print(f"Total DeepPCB samples found: {len(samples)}")

    model = YOLO(str(MODEL_PATH))

    rows = []

    for i, sample in enumerate(samples, start=1):
        sample_id = sample["sample_id"]
        img_path = str(sample["test_path"])

        print(f"[{i}/{len(samples)}] Running inference on {sample_id}")

        results = model.predict(
            source=img_path,
            imgsz=640,
            conf=0.25,
            save=False,
            verbose=False,
            device=0
        )

        # Since source is one image, results list has one element
        result = results[0]

        # Count predicted boxes directly
        pred_count = 0
        if result.boxes is not None:
            pred_count = len(result.boxes)

        gt_boxes = parse_annotation_file(sample["label_path"])
        gt_count = len(gt_boxes)

        rows.append({
            "sample_id": sample_id,
            "gt_count": gt_count,
            "pred_count": pred_count
        })

    df = pd.DataFrame(rows)

    per_image_csv = OUTPUT_DIR / "yolo_all1500_per_image_counts.csv"
    df.to_csv(per_image_csv, index=False)

    total_samples = len(df)
    avg_gt = df["gt_count"].mean()
    avg_pred = df["pred_count"].mean()
    diff_from_gt = avg_pred - avg_gt
    median_gt = df["gt_count"].median()
    median_pred = df["pred_count"].median()
    max_pred = df["pred_count"].max()

    summary_df = pd.DataFrame([{
        "Metric": "Total samples", "YOLO11m": total_samples
    }, {
        "Metric": "Average ground-truth defects / image", "YOLO11m": round(avg_gt, 2)
    }, {
        "Metric": "Average predicted regions / image", "YOLO11m": round(avg_pred, 2)
    }, {
        "Metric": "Difference from ground truth", "YOLO11m": round(diff_from_gt, 2)
    }, {
        "Metric": "Median ground-truth defects / image", "YOLO11m": round(median_gt, 2)
    }, {
        "Metric": "Median predicted regions / image", "YOLO11m": round(median_pred, 2)
    }, {
        "Metric": "Maximum predicted regions", "YOLO11m": int(max_pred)
    }])

    summary_csv = OUTPUT_DIR / "yolo_all1500_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    print("\nDone.")
    print(summary_df)
    print(f"\nSaved per-image counts to: {per_image_csv}")
    print(f"Saved summary table to: {summary_csv}")


if __name__ == "__main__":
    main()