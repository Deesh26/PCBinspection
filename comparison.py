from pathlib import Path
import pandas as pd

from src.data_loader import get_all_deeppcb_samples, parse_annotation_file

DATASET_ROOT = Path(r"C:\Users\Admin\Desktop\Machine Vision\Project\data\DeepPCB-master")
YOLO_TEST_IMAGE_DIR = Path(r"C:\Users\Admin\Desktop\Machine Vision\Project\yolo_data\images\test")
YOLO_LABEL_DIR = Path(r"C:\Users\Admin\Desktop\Machine Vision\Project\runs\detect\runs_deeppcb\deeppcb_test_inference_eval\labels")

# Fill these with your final classical results
METHOD1_AVG_GT = 6.684444
METHOD1_AVG_PRED = 11.18

METHOD2_AVG_GT = 6.684444
METHOD2_AVG_PRED = 8.455333333333334

# Fill these with your final YOLO validation/test results
YOLO_PRECISION = 0.975
YOLO_RECALL = 0.954
YOLO_MAP50 = 0.986
YOLO_MAP50_95 = 0.639
YOLO_INFERENCE_MS = 25.4
YOLO_TOTAL_MS = 31.3


def main():
    output_dir = Path("evaluation_results")
    output_dir.mkdir(parents=True, exist_ok=True)

    test_ids = {p.stem for p in YOLO_TEST_IMAGE_DIR.glob("*.jpg")}
    yolo_txt_ids = {p.stem for p in YOLO_LABEL_DIR.glob("*.txt")} if YOLO_LABEL_DIR.exists() else set()

    missing_txt = sorted(test_ids - yolo_txt_ids)

    # Warning report
    warning_rows = []
    warning_rows.append({
        "num_test_images": len(test_ids),
        "num_yolo_txt_files": len(yolo_txt_ids),
        "missing_txt_count": len(missing_txt),
        "yolo_label_dir_exists": YOLO_LABEL_DIR.exists()
    })

    pd.DataFrame(warning_rows).to_csv(output_dir / "yolo_label_check.csv", index=False)

    if missing_txt:
        pd.DataFrame({"missing_sample_id": missing_txt}).to_csv(
            output_dir / "missing_yolo_txt_files.csv", index=False
        )
        print("WARNING: Some YOLO txt prediction files are missing.")
        print(f"Missing count: {len(missing_txt)}")
    else:
        print("All YOLO txt prediction files are present.")

    # Presentation-ready comparison table
    rows = [
        {
            "Method": "Method 1",
            "Type": "Basic Classical Inspection",
            "Avg GT Regions / Image": round(METHOD1_AVG_GT, 2),
            "Avg Predicted Regions / Image": round(METHOD1_AVG_PRED, 2),
            "Precision": "",
            "Recall": "",
            "F1-score": "",
            "mAP@50": "",
            "mAP@50:95": "",
            "Runtime / Image (ms)": "",
            "Key Strength": "Simple and interpretable",
            "Key Limitation": "Higher false-positive tendency"
        },
        {
            "Method": "Method 2.1",
            "Type": "Improved Classical Inspection",
            "Avg GT Regions / Image": round(METHOD2_AVG_GT, 2),
            "Avg Predicted Regions / Image": round(METHOD2_AVG_PRED, 2),
            "Precision": "",
            "Recall": "",
            "F1-score": "",
            "mAP@50": "",
            "mAP@50:95": "",
            "Runtime / Image (ms)": "",
            "Key Strength": "Cleaner detections than Method 1",
            "Key Limitation": "Still over-detects on hard cases"
        },
        {
            "Method": "YOLO11m",
            "Type": "Deep Learning Detector",
            "Avg GT Regions / Image": round(METHOD2_AVG_GT, 2),
            "Avg Predicted Regions / Image": "",
            "Precision": YOLO_PRECISION,
            "Recall": YOLO_RECALL,
            "F1-score": "",
            "mAP@50": YOLO_MAP50,
            "mAP@50:95": YOLO_MAP50_95,
            "Runtime / Image (ms)": YOLO_TOTAL_MS,
            "Key Strength": "Best localization and classification",
            "Key Limitation": "Requires training and more compute"
        }
    ]

    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "presentation_ready_comparison.csv", index=False)

    print("\nSaved:")
    print(output_dir / "yolo_label_check.csv")
    print(output_dir / "presentation_ready_comparison.csv")
    if missing_txt:
        print(output_dir / "missing_yolo_txt_files.csv")


if __name__ == "__main__":
    main()