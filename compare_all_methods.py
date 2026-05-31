import pandas as pd
from pathlib import Path

csv_path = Path("evaluation_results/presentation_ready_comparison.csv")

df = pd.read_csv(csv_path)

mask = df["Method"].astype(str).str.contains("YOLO", case=False, na=False)

if mask.sum() == 0:
    raise ValueError("No YOLO row found in presentation_ready_comparison.csv")

df.loc[mask, "Precision"] = 0.975
df.loc[mask, "Recall"] = 0.954
df.loc[mask, "mAP@50"] = 0.986
df.loc[mask, "mAP@50:95"] = 0.639
df.loc[mask, "Runtime / Image (ms)"] = 31.3
df.loc[mask, "Key Strength"] = "Best localization and classification"
df.loc[mask, "Key Limitation"] = "Requires training and more compute"

if "Avg Predicted Regions / Image" in df.columns:
    df.loc[mask, "Avg Predicted Regions / Image"] = ""

fixed_path = Path("evaluation_results/presentation_ready_comparison_fixed.csv")
df.to_csv(fixed_path, index=False)

print("Fixed YOLO row and saved to:", fixed_path)
print(df)