from src.data_loader import get_all_deeppcb_samples, parse_annotation_file

DATASET_ROOT = r"C:\Users\Admin\Desktop\Machine Vision\Project\data\DeepPCB-master"

samples = get_all_deeppcb_samples(DATASET_ROOT)

print("Total samples found:", len(samples))
print()

for s in samples[:3]:
    print("Sample ID :", s["sample_id"])
    print("Temp path :", s["temp_path"])
    print("Test path :", s["test_path"])
    print("Label path:", s["label_path"])
    print("Boxes     :", parse_annotation_file(s["label_path"])[:2])
    print("-" * 60)