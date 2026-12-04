from pathlib import Path
import struct
import numpy as np
import pandas as pd

from scipy.signal import butter, filtfilt, hilbert
from PIL import Image

root_folder = Path(r"C:\Users\gupta\HTIC\new_annotation_pipeline_nov26_final\data")
csv_file = Path(r"C:\Users\gupta\HTIC\new_annotation_pipeline_nov26_final\demo.csv")

# Output folders
temp_array_folder = Path(r"C:\Users\gupta\HTIC\new_annotation_pipeline_nov26_final\temp_arrays")
full_m_mode = Path(r"C:\Users\gupta\HTIC\new_annotation_pipeline_nov26_final\full_m_mode")

temp_array_folder.mkdir(parents=True, exist_ok=True)
full_m_mode.mkdir(parents=True, exist_ok=True)

# Processing parameters
width = 1024

num_floats = 4000
frame_size = 16000

lowcut = 1e6
highcut = 20e6
fs = 80e6
order = 4

total_sgl_count = 0
total_frames = 0
successful_images = 0


def butter_bandpass(lowcut, highcut, fs, order):
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = butter(order, [low, high], btype='band')
    return b, a

def butter_bandpass_filter(data, lowcut, highcut, fs, order):
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    y = filtfilt(b, a, data)
    return y

def IEEE_to_floatingpoint(binary_data):
    chunk_size = 4
    chunks = [
        binary_data[i:i + chunk_size]
        for i in range(0, len(binary_data), chunk_size)
    ]
    floating_values = [
        struct.unpack('f', chunk[::-1])[0]
        for chunk in chunks
    ]
    return floating_values

df = pd.read_csv(csv_file)
print("CSV loaded successfully")
print("Files listed in CSV:", len(df))

for index, row in df.iterrows():
    participant = str(row["Participant ID"]).strip()
    trial = str(row["Trial"]).strip()
    file_num = str(row["File Number"]).strip()
    filename = str(row["RF File Name"]).strip()

    # Locate file using participant and trial details
    file_path = (
        root_folder
        / participant
        / "RF"
        / trial
		/ file_num
        / filename
    )
    
#     print("FILE PATH", file_path)
    # Fallback: search recursively if the expected path does not exist
    if not file_path.is_file():

        matches = list(root_folder.rglob(filename))

        if not matches:
            print(f"\nFile not found: {filename}")
            continue

        if len(matches) > 1:
            print(f"\nMultiple matches found: {filename}")
            print("Skipping to avoid processing the wrong file.")
            continue

        file_path = matches[0]

    total_sgl_count += 1

    # Use original filename without extension
    file_name = file_path.stem
    file_name = file_name.replace("Middle Name_Last Name_Left Carotid_Sup_(80MSps_4000_250Hz)", "XKCD")
    print("SHORT FILE NAME", file_name)

    print("\n--------------------------------")
    print("Participant :", participant)
    print("Trial       :", trial)
    print("File Name   :", file_name)

    # Create temporary array folder
    output_array_folder = temp_array_folder / file_name

    output_array_folder.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # 6. READ AND PROCESS FRAMES
    # --------------------------------------------------
    file_size = file_path.stat().st_size
    possible_frames = file_size // frame_size
    print("Possible Frames:", possible_frames)

    frame_num = 0
    with open(file_path, "rb") as f:
        while True:
            frame_data = f.read(frame_size)
            if len(frame_data) == 0:
                break
            if len(frame_data) < frame_size:
                print("Short frame, skipped")
                break

            frame_data_floating = IEEE_to_floatingpoint(frame_data)
            floating_values = np.asarray(
                frame_data_floating[350:]
            )
            zero_array = np.zeros(350)
            floating_values_concate = np.concatenate(
                [zero_array, floating_values]
            )
            sub_array_filt = butter_bandpass_filter(
                floating_values_concate,
                lowcut,
                highcut,
                fs,
                order=order
            )
            sub_array_filt_env = np.abs(
                hilbert(sub_array_filt)
            )
            np.save(
                output_array_folder /
                f"frame_{frame_num:05d}_{frame_num * 16000}.npy",
                sub_array_filt_env.astype(np.float32)
            )
            frame_num += 1

    total_frames += frame_num

    print("Frames Processed:", frame_num)

    if frame_num == 0:
        print("No frames generated. Skipping image.")
        continue

    # --------------------------------------------------
    # 7. LOAD AND STITCH FRAMES
    # --------------------------------------------------

    frame_files = sorted(
        output_array_folder.glob("frame_*.npy")
    )

    if not frame_files:
        print("No frame arrays found.")
        continue

    frames = [
        np.load(frame_file)
        for frame_file in frame_files
    ]

    stitched_array = np.vstack(frames)

    print("Stitched Array Shape:", stitched_array.shape)

    # --------------------------------------------------
    # 8. INTENSITY NORMALIZATION
    # --------------------------------------------------

    min_val = np.percentile(stitched_array, 1)
    max_val = np.percentile(stitched_array, 99)

    if max_val <= min_val:
        print("Invalid intensity range. Skipping image.")
        continue

    clipped_array = np.clip(
        stitched_array,
        min_val,
        max_val
    )

    normalized_array = (
        (clipped_array - min_val) /
        (max_val - min_val) * 255
    ).astype(np.uint8)

    # --------------------------------------------------
    # 9. CREATE M-MODE IMAGE
    # --------------------------------------------------

    image = Image.fromarray(normalized_array, mode="L")

    image = image.resize(
        (width, image.height * 2),
        resample=Image.Resampling.LANCZOS
    )

    # Image name same as original SGL filename
    output_path = full_m_mode / f"{file_name}.png"

    image.save(output_path)

    successful_images += 1

    print("M-mode image saved:", output_path)

    print("--------------------------------")


# --------------------------------------------------
# 10. FINAL SUMMARY
# --------------------------------------------------

print("\n========================================")
print("          PROCESSING SUMMARY")
print("========================================")

print("Files listed in CSV     :", len(df))
print("SGL files processed     :", total_sgl_count)
print("Total frames processed  :", total_frames)
print("M-mode images generated :", successful_images)

print("\nM-mode output folder:")
print(full_m_mode)

print("========================================")