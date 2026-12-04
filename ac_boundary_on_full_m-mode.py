
import cv2
import os
import csv
import numpy as np
from pathlib import Path

image_folder = Path(
    r"C:\Users\gupta\HTIC\new_annotation_pipeline_nov26_final\full_m_mode"
)

csv_path = Path(
    r"C:\Users\gupta\HTIC\new_annotation_pipeline_nov26_final\annotations.csv"
)

VIEW_HEIGHT = 1800
INFO_BAR_HEIGHT = 45
scroll_step = 600


def annotate_image(img, filename):

    height, width = img.shape[:2]

    boxes = []
    scroll_y = 0
    drag_start = None
    drag_end = None

    max_scroll = max(0, height - VIEW_HEIGHT)

    def mouse_callback(event, x, y, flags, param):

        nonlocal scroll_y, drag_start, drag_end

        if event == cv2.EVENT_LBUTTONDOWN:

            if 10 <= x <= 110 and 10 <= y <= 50:
                if boxes:
                    boxes.pop()
                return

            drag_start = scroll_y + y
            drag_end = drag_start

        elif event == cv2.EVENT_MOUSEMOVE:

            if drag_start is not None:
                drag_end = scroll_y + y

        elif event == cv2.EVENT_LBUTTONUP:

            if drag_start is not None:

                drag_end = scroll_y + y

                y1 = min(drag_start, drag_end)
                y2 = max(drag_start, drag_end)

                y1 = max(0, min(height, y1))
                y2 = max(0, min(height, y2))

                if y2 > y1:
                    boxes.append((y1, y2))

                drag_start = None
                drag_end = None

        elif event == cv2.EVENT_MOUSEWHEEL:

            if flags > 0:
                scroll_y = max(0, scroll_y - scroll_step)
            else:
                scroll_y = min(max_scroll, scroll_y + scroll_step)

    cv2.namedWindow("Image", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("Image", mouse_callback)

    print("\nControls:")
    print("UP / W     : Scroll up")
    print("DOWN / S   : Scroll down")
    print("U          : Undo")
    print("ENTER      : Save")
    print("Q          : Quit")
    print("Mouse wheel: Scroll")

    while True:

        end_y = min(scroll_y + VIEW_HEIGHT, height)

        display = img[scroll_y:end_y].copy()

        # Undo button
        cv2.rectangle(
            display, (10, 10), (110, 50),
            (100, 100, 100), -1
        )

        cv2.putText(
            display, "UNDO", (25, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (255, 255, 255), 2
        )

        # Draw existing boxes
        for y1, y2 in boxes:

            if y2 > scroll_y and y1 < end_y:

                local_y1 = max(0, y1 - scroll_y)
                local_y2 = min(end_y, y2) - scroll_y

                cv2.rectangle(
                    display,
                    (0, local_y1),
                    (width - 1, local_y2),
                    (0, 255, 0), 2
                )

        # Draw current selection
        if drag_start is not None and drag_end is not None:

            y1 = min(drag_start, drag_end)
            y2 = max(drag_start, drag_end)

            if y2 >= scroll_y and y1 < end_y:

                local_y1 = max(0, y1 - scroll_y)
                local_y2 = min(end_y, y2) - scroll_y

                cv2.rectangle(
                    display,
                    (0, local_y1),
                    (width - 1, local_y2),
                    (0, 0, 255), 2
                )

        # Information bar
        info_bar = np.zeros(
            (INFO_BAR_HEIGHT, width, 3),
            dtype=np.uint8
        )

        info_bar[:] = (45, 45, 45)

        shortcuts = (
            "UP/W: Scroll Up | DOWN: Scroll Down | "
            "U: Undo | ENTER: Save | Q: Quit | "
            "Mouse Wheel: Scroll"
        )

        cv2.putText(
            info_bar,
            shortcuts,
            (10, 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

        combined_display = np.vstack((display, info_bar))

        cv2.imshow("Image", combined_display)

        key = cv2.waitKeyEx(30)

        # Print key codes for debugging
        if key != -1:
            print("KEY:", key)

        # UP arrow
        if key in (2490368, 65362, 63232, 0x260000):

            scroll_y = max(0, scroll_y - scroll_step)

        # DOWN arrow
        elif key in (2621440, 65364, 63233, 0x280000):

            scroll_y = min(max_scroll, scroll_y + scroll_step)

        # Alternative scrolling using W
        elif key in (ord('w'), ord('W')):

            scroll_y = max(0, scroll_y - scroll_step)

        # Alternative scrolling using D
        elif key in (ord('d'), ord('D')):

            scroll_y = min(max_scroll, scroll_y + scroll_step)

        # Undo
        elif key in (ord('u'), ord('U')):

            if boxes:
                boxes.pop()

        # Save
        elif key in (13, 10):

            break

        # Quit
        elif key in (ord('q'), ord('Q')):

            cv2.destroyAllWindows()
            return None

    cv2.destroyAllWindows()

    return boxes


# ==========================================
# MAIN ANNOTATION PIPELINE
# ==========================================

all_data = {}

for filename in os.listdir(image_folder):

    path = image_folder / filename

    img = cv2.imread(str(path))

    if img is None:
        print("Skipping:", filename)
        continue

    height = img.shape[0]

    boxes = annotate_image(img, filename)

    if boxes is None:
        break

    boxes = sorted(boxes)

    # Merge overlapping boxes
    merged = []

    for box in boxes:

        if merged and box[0] <= merged[-1][1]:

            merged[-1] = (
                merged[-1][0],
                max(merged[-1][1], box[1])
            )

        else:
            merged.append(box)

    # Calculate non-bounding intervals
    non_bounding = []

    cursor = 0

    for y1, y2 in merged:

        if y1 > cursor:
            non_bounding.append((cursor, y1))

        cursor = max(cursor, y2)

    if cursor < height:
        non_bounding.append((cursor, height))

    all_data[filename] = {
        "bounding_boxes_noise": merged,
        "non_bounding_artery": non_bounding
    }

    print(filename, all_data[filename])


# ==========================================
# EXPORT CSV
# ==========================================

with open(csv_path, "w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "file_name",
        "non_bounding_artery",
        "bounding_boxes_noise"
    ])

    for filename, data in all_data.items():

        file_name = os.path.splitext(filename)[0]

        non_bounding_half = [
            (start // 2, end // 2)
            for start, end in data["non_bounding_artery"]
        ]

        bounding_boxes_half = [
            (start // 2, end // 2)
            for start, end in data["bounding_boxes_noise"]
        ]

        writer.writerow([
            file_name,
            str(non_bounding_half),
            str(bounding_boxes_half)
        ])

print(f"Annotations exported to: {csv_path}")