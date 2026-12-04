from pathlib import Path
import os
import numpy as np
import matplotlib.pyplot as plt

root_folder = Path(r"C:\Users\gupta\HTIC\new_annotation_pipeline_nov26_final")
arrays_folder = root_folder / "splitted_arrays"

height = 128
width = 1024

for folder in sorted(arrays_folder.iterdir()):
# for folder in sorted(arrays_folder.iterdir())[:2]:
    folder_name = str(folder)
    file_name = folder_name.split("\\")[-1]
    print(file_name)
        
    image_folder = root_folder / "m-mode" / file_name / "negative" / "images"
    label_folder = root_folder / "m-mode" / file_name / "negative" / "labels"
    image_folder.mkdir(parents=True, exist_ok=True)
    label_folder.mkdir(parents=True, exist_ok=True)
    
    if folder.is_dir():
        negative_folder = folder / "negative"
        if not negative_folder.exists():
            continue
        
        files = sorted(
            [f for f in negative_folder.iterdir() if f.is_file()]
        )
        file_start = 0
        
        while file_start < len(files):
            image_data = []
            batch_files = files[file_start:file_start + 20]
            frame_number = str(batch_files[0]).split("\\")[-1].split(".")[0].split("_")[-1]

            for file in batch_files:
                data = np.load(file)
                image_data.append(data)
            
            frame_start =  0
            frames_array = np.vstack(image_data)
            normalized_array = (frames_array - np.min(frames_array)) / (np.max(frames_array) - np.min(frames_array))

            plt.ioff()
            plt.imshow(normalized_array, cmap='gray', aspect='auto')
            plt.axis('off')
            fig = plt.gcf()
            fig.set_size_inches(width / plt.gcf().dpi, height / plt.gcf().dpi)

            plt.subplots_adjust(left=0, right=1, bottom=0, top=1)

            image_path = f"{file_name}_NLRAW_{frame_number}.jpeg"
            image_path = os.path.join(image_folder, image_path)
            plt.savefig(image_path, format='jpeg', bbox_inches='tight', pad_inches=0)
            plt.close(fig)
            
            txt_path = f"{file_name}_NLRAW_{frame_number}.txt"
            txt_path = Path(os.path.join(label_folder, txt_path))
            txt_path.touch(exist_ok = True)
            
            file_start += 15
    print("\n", "----------------------", "\n")