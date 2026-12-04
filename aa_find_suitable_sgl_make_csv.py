import os
import csv
import warnings

root_folder = r"C:\Users\gupta\HTIC\new_annotation_pipeline_nov26_final\data"
if not os.path.exists(root_folder):
    warnings.warn(f"WARNING: Root folder does not exist: {root_folder}")

csv_file = r"C:\Users\gupta\HTIC\new_annotation_pipeline_nov26_final\demo.csv"

minimum_kb = 314
MIN_SIZE_BYTES = minimum_kb * 1024

results = []

rf_count = 0
trial_count = 0
sgl_count = 0

# Traverse all folders
for current_path, dirs, files in os.walk(root_folder):
    # Identify RF folders
    if os.path.basename(current_path).strip().lower() == "rf":
        rf_count += 1
        # Search all Trial folders inside RF
        for trial_path, subdirs, trial_files in os.walk(current_path):
            if os.path.basename(trial_path).strip().lower().startswith("trial"):
                trial_count += 1
                for filename in trial_files:
                    if filename.lower().endswith("_rf.sgl"):
                        sgl_count += 1
                        file_path = os.path.join(trial_path, filename)
                        file_size = os.path.getsize(file_path)
                        file_number = filename.split("_")[-2]
                        # Include files >= 5 KB
                        if file_size >= MIN_SIZE_BYTES:
                            participant = os.path.basename(
                                os.path.dirname(current_path)
                            )
                            trial = os.path.basename(trial_path)
                            results.append([
                                participant,
                                trial,
								file_number,
                                filename,
                                round(file_size / 1024, 2)
                            ])

# Write CSV
with open(csv_file, "w", newline="", encoding="utf-8-sig") as f:

    writer = csv.writer(f)

    writer.writerow([
        "Participant ID",
        "Trial",
		"File Number",
        "RF File Name",
        "File Size (KB)"
    ])

    writer.writerows(results)

# Summary
print("\n========== RF FILE SEARCH SUMMARY ==========")
print(f"RF folders found       : {rf_count}")
print(f"Trial folders found    : {trial_count}")
print(f"RF SGL files found     : {sgl_count}")
print(f"Files >= {minimum_kb} KB          : {len(results)}")
print(f"\nCSV saved at:\n{csv_file}")
print("============================================")