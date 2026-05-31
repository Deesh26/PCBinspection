from pathlib import Path
import cv2

CLASS_MAP = {
    1: "open",
    2: "short",
    3: "mousebite",
    4: "spur",
    5: "pin_hole",
    6: "spurious_copper"
}


def load_image(image_path, grayscale=False):
    image_path = Path(image_path)
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    img = cv2.imread(str(image_path), flag)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")
    return img


def parse_annotation_file(label_path):
    """
    Parses DeepPCB annotation format:
    x1 y1 x2 y2 class_id
    """
    label_path = Path(label_path)
    boxes = []

    if not label_path.exists():
        return boxes

    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue

            x1, y1, x2, y2, class_id = map(int, parts)
            boxes.append({
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "class_id": class_id,
                "class_name": CLASS_MAP.get(class_id, f"class_{class_id}")
            })

    return boxes
def get_all_deeppcb_samples(dataset_root):
    """
    Finds all valid DeepPCB samples from PCBData.
    Returns list of dictionaries:
    {
        'sample_id': '00041000',
        'temp_path': Path(...),
        'test_path': Path(...),
        'label_path': Path(...)
    }
    """
    dataset_root = Path(dataset_root)
    pcbdata_root = dataset_root / "PCBData"
    samples = []
    for group_dir in sorted(pcbdata_root.glob("group*")):
        if not group_dir.is_dir():
            continue

        group_name = group_dir.name.replace("group", "")   # e.g. group00041 -> 00041
        image_dir = group_dir / group_name                 # e.g. group00041/00041
        label_dir = group_dir / f"{group_name}_not"        # e.g. group00041/00041_not
        if not image_dir.exists() or not label_dir.exists():
            continue
        temp_files = sorted(image_dir.glob("*_temp.jpg"))
        for temp_path in temp_files:
            sample_id = temp_path.stem.replace("_temp", "")   # e.g. 00041000
            test_path = image_dir / f"{sample_id}_test.jpg"
            label_path = label_dir / f"{sample_id}.txt"

            if test_path.exists():
                samples.append({
                    "sample_id": sample_id,
                    "temp_path": temp_path,
                    "test_path": test_path,
                    "label_path": label_path
                })
    return samples


def load_split_ids(split_file):
    split_file = Path(split_file)
    if not split_file.exists():
        return []

    with open(split_file, "r") as f:
        return [line.strip() for line in f if line.strip()]


def filter_samples_by_ids(samples, valid_ids):
    valid_ids = set(valid_ids)
    return [s for s in samples if s["sample_id"] in valid_ids]