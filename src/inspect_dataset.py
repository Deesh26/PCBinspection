from pathlib import Path
from collections import Counter, defaultdict
import os
import re


try:
    import cv2
except ImportError:
    cv2 = None

# =========================
# CHANGE THIS ONLY IF NEEDED
# =========================
DATASET_ROOT = Path(r"C:\Users\Admin\Desktop\Machine Vision\Project\data\DeepPCB-master")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
LABEL_EXTS = {".txt", ".xml", ".json", ".csv"}

CLASS_NAMES = [
    "open",
    "short",
    "mousebite",
    "spur",
    "pin hole",
    "spurious copper",
]

def print_header(title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)

def safe_read_text(path, max_chars=1000):
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
        return text[:max_chars]
    except Exception as e:
        return f"[Could not read: {e}]"

def list_tree(root, max_depth=3, max_entries_per_dir=20):
    root = Path(root)

    def _depth(p):
        return len(p.relative_to(root).parts)

    for current_root, dirs, files in os.walk(root):
        current_path = Path(current_root)
        depth = _depth(current_path)
        if depth > max_depth:
            dirs[:] = []
            continue

        indent = "    " * depth
        rel = "." if current_path == root else str(current_path.relative_to(root))
        print(f"{indent}[DIR] {rel}")

        shown_dirs = sorted(dirs)[:max_entries_per_dir]
        shown_files = sorted(files)[:max_entries_per_dir]

        for d in shown_dirs:
            print(f"{indent}    <D> {d}")
        if len(dirs) > max_entries_per_dir:
            print(f"{indent}    ... ({len(dirs) - max_entries_per_dir} more dirs)")

        for f in shown_files:
            print(f"{indent}    <F> {f}")
        if len(files) > max_entries_per_dir:
            print(f"{indent}    ... ({len(files) - max_entries_per_dir} more files)")

def gather_files(root):
    all_files = list(root.rglob("*"))
    image_files = [p for p in all_files if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    label_files = [p for p in all_files if p.is_file() and p.suffix.lower() in LABEL_EXTS]
    other_files = [p for p in all_files if p.is_file() and p.suffix.lower() not in IMAGE_EXTS | LABEL_EXTS]
    return image_files, label_files, other_files

def summarize_extensions(files):
    return Counter(p.suffix.lower() for p in files)

def summarize_by_parent(files, root):
    counts = Counter(str(p.parent.relative_to(root)) for p in files)
    return counts

def inspect_images(image_files, max_samples=10):
    if cv2 is None:
        print("OpenCV not installed, skipping image shape inspection.")
        return

    print_header("Sample Image Inspection")
    for p in image_files[:max_samples]:
        img = cv2.imread(str(p))
        shape = None if img is None else img.shape
        print(f"{p} -> shape={shape}")

def find_candidate_dirs(files, keywords):
    matches = defaultdict(list)
    for p in files:
        parts = [x.lower() for x in p.parts]
        for kw in keywords:
            if any(kw in part for part in parts):
                matches[kw].append(p)
    return matches

def normalize_stem_for_pairing(name):
    s = name.lower()
    s = re.sub(r"(template|test|img|image|ref|gt)", "", s)
    s = re.sub(r"[_\-\s]+", "", s)
    return s

def guess_pairings(image_files):
    print_header("Guessing Template/Test Pairings")

    by_dir = defaultdict(list)
    for p in image_files:
        by_dir[str(p.parent)].append(p)

    print("Top image directories by count:")
    for d, c in Counter({k: len(v) for k, v in by_dir.items()}).most_common(10):
        print(d, "->", c)

    template_like = [p for p in image_files if "template" in str(p).lower() or "ref" in str(p).lower()]
    test_like = [p for p in image_files if "test" in str(p).lower()]

    if template_like and test_like:
        print(f"\nFound {len(template_like)} template-like images and {len(test_like)} test-like images.")

        test_map = defaultdict(list)
        for p in test_like:
            test_map[normalize_stem_for_pairing(p.stem)].append(p)

        matched = []
        for t in template_like:
            key = normalize_stem_for_pairing(t.stem)
            if key in test_map:
                matched.append((t, test_map[key][0]))

        print(f"Guessed matched pairs: {len(matched)}")
        for t, te in matched[:10]:
            print("TEMPLATE:", t)
            print("TEST    :", te)
            print("-" * 60)
    else:
        print("Could not clearly identify template/test folders from names alone.")

def inspect_labels(label_files, max_samples=10):
    print_header("Sample Annotation Files")
    if not label_files:
        print("No label files found.")
        return

    for p in label_files[:max_samples]:
        print(f"\nFILE: {p}")
        print(safe_read_text(p, max_chars=1200))
        print("-" * 80)

def infer_label_format(label_files):
    print_header("Inferring Label Format")
    if not label_files:
        print("No label files found.")
        return

    txt_files = [p for p in label_files if p.suffix.lower() == ".txt"]
    xml_files = [p for p in label_files if p.suffix.lower() == ".xml"]
    json_files = [p for p in label_files if p.suffix.lower() == ".json"]
    csv_files = [p for p in label_files if p.suffix.lower() == ".csv"]

    print(f".txt files : {len(txt_files)}")
    print(f".xml files : {len(xml_files)}")
    print(f".json files: {len(json_files)}")
    print(f".csv files : {len(csv_files)}")

    sample_pool = txt_files[:5] + xml_files[:3] + json_files[:3] + csv_files[:3]
    for p in sample_pool:
        snippet = safe_read_text(p, 500).lower()
        print(f"\n{p.name}:")
        if "<annotation" in snippet or "<object>" in snippet:
            print("Likely Pascal VOC XML.")
        elif "{" in snippet and "}" in snippet:
            print("Likely JSON format.")
        elif re.search(r"^\d+\s+[\d\.]+\s+[\d\.]+\s+[\d\.]+\s+[\d\.]+", snippet, flags=re.M):
            print("Possibly YOLO txt labels.")
        elif any(cls in snippet for cls in [c.lower() for c in CLASS_NAMES]):
            print("Contains readable class names.")
        else:
            print("Unknown/simple text format.")

def search_for_class_names(root):
    print_header("Searching for Known Class Names in Text Files")
    counts = Counter()
    matched_files = defaultdict(list)

    text_files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in LABEL_EXTS | {".md", ".py"}]

    for p in text_files:
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore").lower()
            for cls in CLASS_NAMES:
                if cls.lower() in txt:
                    counts[cls] += txt.count(cls.lower())
                    if len(matched_files[cls]) < 5:
                        matched_files[cls].append(str(p))
        except Exception:
            pass

    print("Class name occurrence counts:")
    for cls in CLASS_NAMES:
        print(f"{cls:16s}: {counts[cls]}")

    print("\nExample files mentioning classes:")
    for cls in CLASS_NAMES:
        if matched_files[cls]:
            print(f"\n{cls}:")
            for f in matched_files[cls]:
                print("  ", f)

def summarize_dataset(root):
    print_header("Basic Dataset Summary")
    image_files, label_files, other_files = gather_files(root)

    print(f"Dataset root exists: {root.exists()}")
    print(f"Total image files: {len(image_files)}")
    print(f"Total label files: {len(label_files)}")
    print(f"Total other files: {len(other_files)}")

    print("\nImage extensions:")
    for ext, count in summarize_extensions(image_files).most_common():
        print(f"  {ext}: {count}")

    print("\nLabel extensions:")
    for ext, count in summarize_extensions(label_files).most_common():
        print(f"  {ext}: {count}")

    print("\nTop parent folders containing images:")
    for folder, count in summarize_by_parent(image_files, root).most_common(15):
        print(f"  {folder}: {count}")

    print("\nTop parent folders containing labels:")
    for folder, count in summarize_by_parent(label_files, root).most_common(15):
        print(f"  {folder}: {count}")

    return image_files, label_files, other_files

def inspect_readme(root):
    print_header("README / Metadata Files")
    candidates = []
    for name in ["README.md", "README.txt", "readme.md", "readme.txt"]:
        candidates.extend(root.rglob(name))

    if not candidates:
        print("No README found.")
        return

    for p in candidates[:5]:
        print(f"\nFILE: {p}")
        print(safe_read_text(p, 2000))
        print("-" * 80)

def main():
    root = DATASET_ROOT

    print_header("DeepPCB Dataset Inspector")
    print(f"Inspecting: {root}")

    if not root.exists():
        print("ERROR: Dataset path does not exist.")
        return

    image_files, label_files, _ = summarize_dataset(root)

    print_header("Folder Tree Preview")
    list_tree(root, max_depth=3, max_entries_per_dir=20)

    inspect_readme(root)
    inspect_images(image_files, max_samples=10)
    guess_pairings(image_files)
    infer_label_format(label_files)
    inspect_labels(label_files, max_samples=8)
    search_for_class_names(root)

    print_header("Done")
    print("Next, paste the terminal output here and I’ll help you write the exact loader for Method 1.")

if __name__ == "__main__":
    main()