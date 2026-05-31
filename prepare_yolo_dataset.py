from pathlib import Path
import shutil
import random
import cv2

from src.data_loader import get_all_deeppcb_samples, parse_annotation_file, load_image

DATASET_ROOT = r"C:\Users\Admin\Desktop\Machine Vision\Project\data\DeepPCB-master"
OUTPUT_ROOT = Path("yolo_data")

DEEPCB_TO_YOLO_CLASS = {
    1: 0,  # open
    2: 1,  # short
    3: 2,  # mousebite
    4: 3,  # spur
    5: 4,  # pin_hole
    6: 5   # spurious_copper
}

CLASS_NAMES = [
    "open",
    "short",
    "mousebite",
    "spur",
    "pin_hole",
    "spurious_copper"
]


def make_dirs():
    for split in ["train", "val", "test"]:
        (OUTPUT_ROOT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUTPUT_ROOT / "labels" / split).mkdir(parents=True, exist_ok=True)


def convert_box_to_yolo(x1, y1, x2, y2, img_w, img_h):
    x_center = ((x1 + x2) / 2.0) / img_w
    y_center = ((y1 + y2) / 2.0) / img_h
    width = (x2 - x1) / img_w
    height = (y2 - y1) / img_h
    return x_center, y_center, width, height


def write_yolo_label_file(gt_boxes, label_out_path, img_w, img_h):
    lines = []

    for box in gt_boxes:
        original_class = box["class_id"]
        yolo_class = DEEPCB_TO_YOLO_CLASS[original_class]

        x_center, y_center, width, height = convert_box_to_yolo(
            box["x1"], box["y1"], box["x2"], box["y2"], img_w, img_h
        )

        line = f"{yolo_class} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"
        lines.append(line)

    with open(label_out_path, "w") as f:
        f.write("\n".join(lines))


def split_samples(samples, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42):
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

    random.seed(seed)
    samples = samples.copy()
    random.shuffle(samples)

    n = len(samples)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_samples = samples[:n_train]
    val_samples = samples[n_train:n_train + n_val]
    test_samples = samples[n_train + n_val:]

    return train_samples, val_samples, test_samples


def copy_and_convert_split(samples, split_name):
    for sample in samples:
        sample_id = sample["sample_id"]

        test_img = load_image(sample["test_path"])
        img_h, img_w = test_img.shape[:2]

        gt_boxes = parse_annotation_file(sample["label_path"])

        image_out_path = OUTPUT_ROOT / "images" / split_name / f"{sample_id}.jpg"
        label_out_path = OUTPUT_ROOT / "labels" / split_name / f"{sample_id}.txt"

        shutil.copy(sample["test_path"], image_out_path)
        write_yolo_label_file(gt_boxes, label_out_path, img_w, img_h)


def write_yaml():
    yaml_text = f"""path: {OUTPUT_ROOT.resolve().as_posix()}
train: images/train
val: images/val
test: images/test

names:
  0: open
  1: short
  2: mousebite
  3: spur
  4: pin_hole
  5: spurious_copper
"""
    with open(OUTPUT_ROOT / "deeppcb.yaml", "w") as f:
        f.write(yaml_text)


def main():
    print("Loading DeepPCB samples...")
    samples = get_all_deeppcb_samples(DATASET_ROOT)
    print("Total samples:", len(samples))

    make_dirs()

    train_samples, val_samples, test_samples = split_samples(
        samples, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42
    )

    print(f"Train: {len(train_samples)}")
    print(f"Val  : {len(val_samples)}")
    print(f"Test : {len(test_samples)}")

    print("Preparing train split...")
    copy_and_convert_split(train_samples, "train")

    print("Preparing val split...")
    copy_and_convert_split(val_samples, "val")

    print("Preparing test split...")
    copy_and_convert_split(test_samples, "test")

    write_yaml()

    print("\nDone.")
    print("YOLO dataset created at:", OUTPUT_ROOT.resolve())
    print("YAML file:", (OUTPUT_ROOT / "deeppcb.yaml").resolve())


if __name__ == "__main__":
    main()