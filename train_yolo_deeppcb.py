from ultralytics import YOLO


def main():
    model = YOLO("yolo11m.pt") 

    model.train(
        data="yolo_data/deeppcb.yaml",
        epochs=50,
        imgsz=640,
        batch=4,
        workers=0,
        project="runs_deeppcb",
        name="yolo11m_deeppcb",
        pretrained=True,
        verbose=True
    )

    print("Training complete.")


if __name__ == "__main__":
    main()