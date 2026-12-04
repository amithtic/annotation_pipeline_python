from pathlib import Path
import os
import struct
import math
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, hilbert
from PIL import Image
import matplotlib.pyplot as plt
import time
import datetime
import pytz
import cv2
import sys

root_folder = Path(r"C:\Users\gupta\HTIC\new_annotation_pipeline_nov26_final")
arrays_folder = root_folder / "splitted_arrays"

x_start = None
x_end = None
drawing = False
object_present = False
height = 128
width = 1024

for folder in sorted(arrays_folder.iterdir()):
# for folder in sorted(arrays_folder.iterdir())[:2]:
    folder_name = str(folder)
    file_name = folder_name.split("\\")[-1]
    print(file_name)

    image_folder = root_folder / "m-mode" / file_name / "positive" / "images"
    label_folder = root_folder / "m-mode" / file_name / "positive" / "labels"
    image_folder.mkdir(parents=True, exist_ok=True)
    label_folder.mkdir(parents=True, exist_ok=True)
    
    if folder.is_dir():
        positive_folder = folder / "positive"
        if not positive_folder.exists():
            continue
        
        files = sorted(
            [f for f in positive_folder.iterdir() if f.is_file()]
        )
        file_start = 0
        
        while file_start < len(files):
            image_data = []
            batch_files = files[file_start:file_start + 20]
            frame_number = str(batch_files[0]).split("\\")[-1].split(".")[0].split("_")[-1]
            for file in batch_files:
                data = np.load(file)
                image_data.append(data)
            
            frames_array = np.vstack(image_data)
            normalized_array = (frames_array - np.min(frames_array)) / (np.max(frames_array) - np.min(frames_array))

            plt.ioff()
            plt.imshow(normalized_array, cmap='gray', aspect='auto')
            plt.axis('off')
            fig = plt.gcf()
            fig.set_size_inches((width / plt.gcf().dpi), (height / plt.gcf().dpi))

            plt.subplots_adjust(left=0, right=1, bottom=0, top=1)
            
            image_type = "PLRAW" # or "NLRAW" or "PLRAW_motion" or "PLRAW_feebel"
            image_path = f"{file_name}_{image_type}_{frame_number}.jpeg"
            image_path = os.path.join(image_folder, image_path)
            fig.canvas.draw()
            image_array = np.asarray(fig.canvas.buffer_rgba())
            image = cv2.cvtColor(image_array, cv2.COLOR_RGBA2BGR)
            image = cv2.resize(image, (width, height))
            plt.close(fig)

            if image is None:
                raise ValueError(f"Could not read image: {image_path}")

            height, width = image.shape[:2]

            x_start = None
            x_end = None
            drawing = False
            object_present = False

            window_name = "Image Annotation"

            def mouse_callback(event, x, y, flags, param):

                global x_start, x_end, drawing, object_present

                if y >= height:
                    return

                if event == cv2.EVENT_LBUTTONDOWN:

                    drawing = True
                    x_start = x
                    x_end = x
                    object_present = True

                elif event == cv2.EVENT_MOUSEMOVE and drawing:

                    x_end = max(0, min(x, width - 1))

                elif event == cv2.EVENT_LBUTTONUP and drawing:

                    x_end = max(0, min(x, width - 1))
                    drawing = False

            x_start = None
            x_end = None
            drawing = False
            object_present = False
            cv2.namedWindow(window_name)
            cv2.setMouseCallback(window_name, mouse_callback)
            
            txt_path = f"{file_name}_{image_type}_{frame_number}.txt"
            txt_path = Path(os.path.join(label_folder, txt_path))
            
            annotation_done = False
            selection_mode = False
            selected_condition = None

            while True:

                display_image = image.copy()

                if object_present and x_start is not None:

                    x_min, x_max = sorted([x_start, x_end])

                    cv2.rectangle(
                        display_image,
                        (x_min, 0),
                        (x_max, height - 1),
                        (0, 255, 0),
                        2
                    )

                # Display selected condition on image
                if selection_mode and selected_condition is not None:

                    cv2.putText(
                        display_image,
                        selected_condition.upper(),
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.2,
                        (0, 255, 0),
                        3,
                        cv2.LINE_AA
                    )

                instruction_height = 50

                instruction_panel = np.zeros(
                    (instruction_height, width, 3),
                    dtype=np.uint8
                )

                if not selection_mode:

                    instructions = "N: No Object | S: Save | R: Reset | Q: Quit"

                else:

                    instructions = "Select Condition: H: Healthy | M: Motion | F: Feeble | R: Back"

                cv2.putText(
                    instruction_panel,
                    instructions,
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA
                )

                combined_display = np.vstack([
                    display_image,
                    instruction_panel
                ])

                cv2.imshow(window_name, combined_display)

                key = cv2.waitKey(20) & 0xFF

                # N: Mark as NO OBJECT
                if key == ord('n') and not selection_mode:

                    nlraw_image_path = image_path.replace("PLRAW", "NLRAW")
                    nlraw_txt_path = str(txt_path).replace("PLRAW", "NLRAW")

                    cv2.imwrite(nlraw_image_path, image)
                    Path(nlraw_txt_path).write_text("")

                    print("Marked as NO OBJECT:", nlraw_txt_path)

                    cv2.destroyWindow(window_name)

                    file_start += 15
                    break

                # S: Move to condition selection
                elif key == ord('s') and not selection_mode:

                    if not object_present or x_start == x_end:
                        print("Please draw the bounding box first.")
                        continue

                    selection_mode = True
                    selected_condition = None

                    print("Select condition: H / M / F")

                # H: Healthy
                elif key == ord('h') and selection_mode:

                    selected_condition = "h"

                # M: Motion
                elif key == ord('m') and selection_mode:

                    selected_condition = "m"

                # F: Feeble
                elif key == ord('f') and selection_mode:

                    selected_condition = "f"

                # ENTER: Confirm and save annotation
                if selection_mode and selected_condition is not None:
                    
                    x_min, x_max = sorted([x_start, x_end])

                    x_center = ((x_min + x_max) / 2) / width
                    y_center = 0.5
                    box_width = (x_max - x_min) / width
                    box_height = 1.0

                    class_id = 0

                    # Add condition to filenames
                    original_stem = Path(image_path).stem
                    original_suffix = Path(image_path).suffix
                    
                    condition_image_path = Path(image_path).with_name(
                        original_stem.replace("PLRAW_",
                                              f"PLRAW_{selected_condition}_", 1)
                        + original_suffix)

                    condition_txt_path = txt_path.with_name(
                        txt_path.stem.replace("PLRAW_",
                                              f"PLRAW_{selected_condition}_", 1)
                        + txt_path.suffix)

                    # Save image
                    cv2.imwrite(str(condition_image_path), image)

                    # Save YOLO annotation
                    with open(condition_txt_path, "w") as f:

                        f.write(
                            f"{class_id} {x_center:.6f} "
                            f"{y_center:.6f} {box_width:.6f} "
                            f"{box_height:.6f}\n"
                        )

                    print("Saved:", condition_image_path.name)
                    print("Saved:", condition_txt_path.name)

                    cv2.destroyWindow(window_name)

                    file_start += 15
                    break

                # R: Reset or return to drawing
                elif key == ord('r'):

                    if selection_mode:

                        selection_mode = False
                        selected_condition = None
                        print("Returned to annotation mode.")

                    else:

                        x_start = None
                        x_end = None
                        drawing = False
                        object_present = False

                # Q: Quit
                elif key == ord('q'):

                    cv2.destroyAllWindows()
                    sys.exit()


    print("\n", "----------------------", "\n")
