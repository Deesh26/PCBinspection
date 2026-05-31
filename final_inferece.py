from ultralytics import YOLO


def main():
    model_path = r"C:\Users\Admin\Desktop\Machine Vision\Project\runs\detect\runs_deeppcb\yolo11m_deeppcb2\weights\best.pt"
    source_dir = r"C:\Users\Admin\Desktop\Machine Vision\Project\yolo_data\images\test"

    model = YOLO(model_path)

    model.predict(
        source=source_dir,
        imgsz=640,
        conf=0.25,
        save=True,
        project="runs_deeppcb",
        name="deeppcb_test_inference",
        exist_ok=True
    )

    print("Inference complete.")


if __name__ == "__main__":
    main()