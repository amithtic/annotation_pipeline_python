
import os
import shutil

subject_folder = r"C:\Users\gupta\HTIC\new_annotation_pipeline_nov26_final\m-mode\VESPA23_KCH_005_BALAMANNI_XKCD_T1_F3_RF"

source_images = os.path.join(subject_folder, "positive", "images")
source_labels = os.path.join(subject_folder, "positive", "labels")

destination_images = os.path.join(subject_folder, "negative", "images")
destination_labels = os.path.join(subject_folder, "negative", "labels")

os.makedirs(destination_images, exist_ok=True)
os.makedirs(destination_labels, exist_ok=True)

count_images = 0
count_labels = 0

for filename in os.listdir(source_images):

    image_path = os.path.join(source_images, filename)

    if os.path.isfile(image_path) and "NLRAW" in filename:

        # Move image
        destination_image_path = os.path.join(destination_images, filename)

        if os.path.exists(destination_image_path):
            print(f"Image skipped: {filename}")
            continue

        shutil.move(image_path, destination_image_path)
        count_images += 1
        print(f"Image moved: {filename}")

        # Find corresponding label (same filename, .txt extension)
        label_filename = os.path.splitext(filename)[0] + ".txt"

        source_label_path = os.path.join(source_labels, label_filename)
        destination_label_path = os.path.join(destination_labels, label_filename)

        if os.path.exists(source_label_path):

            if os.path.exists(destination_label_path):
                print(f"Label skipped: {label_filename}")
            else:
                shutil.move(source_label_path, destination_label_path)
                count_labels += 1
                print(f"Label moved: {label_filename}")

        else:
            print(f"Label not found: {label_filename}")

print("\n========== SUMMARY ==========")
print(f"Images moved : {count_images}")
print(f"Labels moved : {count_labels}")
