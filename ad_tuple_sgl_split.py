import pandas as pd
import ast
import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import shutil

csv_file = pd.read_csv(r"C:\Users\gupta\HTIC\new_annotation_pipeline_nov26_final\annotations.csv")
root_folder = r"C:\Users\gupta\HTIC\new_annotation_pipeline_nov26_final"

for index, row in csv_file.iterrows():
    print("    ")
    file_name = str(row["file_name"]).strip()    
    new_folder = os.path.join(root_folder, "splitted_arrays", file_name)
    
    positive_folder = os.path.join(new_folder, "positive")
    negative_folder = os.path.join(new_folder, "negative")

    os.makedirs(positive_folder, exist_ok=True)
    os.makedirs(negative_folder, exist_ok=True)

    print(f"Filename       : {file_name}")
    print(f"Source folder  : {root_folder}/temp_arrays/{file_name}")
    print(f"Output folder  : {new_folder}")
    
    folder_path = os.path.join(root_folder, "temp_arrays", file_name)
    
    if not os.path.isdir(folder_path):
        print("WARNING: Source folder does not exist!")
        break

    positive_arrays = ast.literal_eval(row["non_bounding_artery"])
    negative_arrays = ast.literal_eval(row["bounding_boxes_noise"])

    def save_arrays(coordinates, destination, label):

        copied_count = 0
        missing_count = 0
        skipped_count = 0

        for i in coordinates:

            a = i[0]
            b = i[1]

            if b - a <= 5:
                skipped_count += 1
                continue

            for x in range(a, b + 1):

                pattern = os.path.join(
                    folder_path,
                    f"frame_{x:05d}_*.npy"
                )

                files = glob.glob(pattern)

                if not files:
                    missing_count += 1
                    continue

                for file in files:

                    destination_file = os.path.join(
                        destination,
                        os.path.basename(file)
                    )

                    shutil.copy2(file, destination_file)

                    copied_count += 1
                    
        print(f"\n{label}:")
        print(f"  Copied   : {copied_count}")
        print(f"  Missing  : {missing_count}")
        print(f"  Skipped  : {skipped_count}")
        print(f"  Saved in : {destination}")

        return copied_count

    positive_count = save_arrays(
        positive_arrays,
        positive_folder,
        "POSITIVE"
    )

    negative_count = save_arrays(
        negative_arrays,
        negative_folder,
        "NEGATIVE"
    )

    print(f"\nCompleted {file_name}")
    print(f"Positive files: {positive_count}")
    print(f"Negative files: {negative_count}")
    print("-------------------------------------", "\n")

print("\nAll processing completed.")

print(" ")
print("++++++++++++++++++++++++++++++++++++++++++")
for root, dirs, files in os.walk("splitted_arrays"):
    print(root, "->", len(files), "files")