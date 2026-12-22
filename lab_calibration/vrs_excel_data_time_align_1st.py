# from projectaria_tools.core.sensor_data import TimeDomain, TimeQueryOptions
# from projectaria_tools.core import data_provider
# from projectaria_tools.core.stream_id import StreamId

# vrs_path = "data/P03_session.vrs"
# dp = data_provider.create_vrs_data_provider(vrs_path)

# # We just *choose* DEVICE_TIME; no dp.time_domains() in this version.
# time_domain = TimeDomain.DEVICE_TIME

# print("VRS opened. Using time domain:", time_domain)



#!/usr/bin/env python3
"""
Extract EyeTrack (camera-et) timestamps from an Aria VRS file and
export them to CSV in DEVICE_TIME.

Columns in the output CSV:
- frame_index: 0..N-1
- device_time_ns: raw DEVICE_TIME in nanoseconds
- device_time_s: DEVICE_TIME in seconds
- t_rel_start_s: seconds relative to first EyeTrack frame

You can then align this CSV with your Excel file by matching or offsetting
`t_rel_start_s` to your calibration time axis.
"""
import os
import csv
import io

from projectaria_tools.core import data_provider
from projectaria_tools.core.stream_id import StreamId

try:
    from PIL import Image
    import numpy as np
except ImportError:
    Image = None
    np = None


# ---------------------------------------------------------------------
# User paths: CHANGE THESE to your actual files
# ---------------------------------------------------------------------
VRS_PATH = "data/P02_session/P02.vrs"
OUTPUT_CSV = "data/P02_session/P02_et_timestamps_temp.csv"
OUTPUT_IMAGES_DIR = "data/P02_session/et_images"
# For final results, copy from WSL home to your Windows folder with: wsl cp ~/et_images/* <output_dir>/et_images/
# And: wsl cp ~/P03_session_et_timestamps.csv <output_dir>/
# ---------------------------------------------------------------------


def get_et_stream_id(provider):
    """
    Try to get the eye-tracking image stream.
    In your logs, the label is 'camera-et'.
    Some docs also mention 'camera-eyetracking', so we try both.
    """
    # Preferred: use label
    for label in ["camera-et", "camera-eyetracking"]:
        try:
            sid = provider.get_stream_id_from_label(label)
            print(f"Using eye-tracking stream label: {label}, id: {sid}")
            return sid
        except Exception:
            continue

    # Fallback: known StreamId for ET on Aria Gen1: "211-1"
    try:
        sid = StreamId("211-1")
        print(f"Using fallback eye-tracking StreamId('211-1'): {sid}")
        return sid
    except Exception as e:
        raise RuntimeError(
            "Could not find eye-tracking stream. "
            "Tried labels 'camera-et', 'camera-eyetracking' and StreamId('211-1')."
        ) from e


def _extract_and_save_image(image_data_obj, record, output_dir, frame_idx, variant_idx):
    """Extract image from ImageData object and save to PNG. Returns path if successful, None otherwise."""
    try:
        # image_data_obj is an ImageData object with to_numpy_array() method
        img_array = None
        
        if hasattr(image_data_obj, "to_numpy_array") and callable(image_data_obj.to_numpy_array):
            img_array = image_data_obj.to_numpy_array()
        
        if img_array is None:
            return None
        
        # Determine variant name from record if possible
        if hasattr(record, "camera_id"):
            vname = f"camera_{record.camera_id}"
        else:
            vname = f"var{variant_idx}"
        
        # Save image
        out_fname = f"frame_{frame_idx:04d}_{vname}.png"
        out_path = os.path.join(output_dir, out_fname)
        
        _save_image_from_data(img_array, out_path)
        return out_path
    except Exception as e:
        return None



def _save_image_from_data(img_data, out_path):
    """Save image data (bytes, array, or PIL Image) to PNG file."""
    if Image is None:
        raise RuntimeError("Pillow required. Install with: pip install pillow")
    
    if isinstance(img_data, Image.Image):
        img_data.save(out_path)
        return
    
    if isinstance(img_data, (bytes, bytearray)):
        try:
            im = Image.open(io.BytesIO(img_data))
            im.save(out_path)
            return
        except Exception:
            pass
    
    if np is not None and isinstance(img_data, np.ndarray):
        im = Image.fromarray(img_data.astype(np.uint8) if img_data.dtype != np.uint8 else img_data)
        im.save(out_path)
        return
    
    raise RuntimeError(f"Cannot save image: unsupported type {type(img_data)}")



def export_et_timestamps(vrs_path: str, output_csv: str, output_images_dir: str = None):
    print(f"Opening VRS: {vrs_path}")
    provider = data_provider.create_vrs_data_provider(vrs_path)
    print("VRS opened. Using DEVICE_TIME capture timestamps.")

    et_stream_id = get_et_stream_id(provider)

    num_frames = provider.get_num_data(et_stream_id)
    print(f"Number of EyeTrack frames: {num_frames}")

    if num_frames == 0:
        print("No EyeTrack frames found. Exiting.")
        return

    # Create output directories
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    if output_images_dir:
        os.makedirs(output_images_dir, exist_ok=True)

    # Collect data: timestamps and image paths
    et_rows = []
    
    for idx in range(num_frames):
        image_data = provider.get_image_data_by_index(et_stream_id, idx)
        
        # Handle both single pair and list of pairs
        if isinstance(image_data, list):
            pairs = image_data
        else:
            pairs = [image_data]
        
        # Get timestamp from first pair
        if not pairs:
            continue
        
        record = pairs[0][1]
        ts_ns = record.capture_timestamp_ns
        ts_s = ts_ns * 1e-9
        
        # Collect image paths
        image_paths = []
        if output_images_dir:
            for i, pair in enumerate(pairs):
                try:
                    image_data_obj = pair[0]  # ImageData object
                    rec = pair[1]  # ImageDataRecord
                    img_path = _extract_and_save_image(image_data_obj, rec, output_images_dir, idx, i)
                    if img_path:
                        image_paths.append(img_path)
                except Exception:
                    pass
        
        # Store row (will compute relative time later)
        et_rows.append({
            "frame_index": idx,
            "device_time_ns": ts_ns,
            "device_time_s": ts_s,
            "et_image_path": ";".join(image_paths) if image_paths else "",
        })
    
    # Compute relative time to first frame
    if et_rows:
        t0_s = et_rows[0]["device_time_s"]
        for row in et_rows:
            row["t_rel_start_s"] = row["device_time_s"] - t0_s
    
    # Write CSV with new column for image paths
    print(f"Writing EyeTrack data to: {output_csv}")
    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "frame_index",
                "device_time_ns",
                "device_time_s",
                "t_rel_start_s",
                "et_image_path",
            ],
        )
        writer.writeheader()
        for row in et_rows:
            writer.writerow(row) 

    if output_images_dir:
        print(f"ET images saved to: {output_images_dir}")
    print("Done.")


def main():
    export_et_timestamps(VRS_PATH, OUTPUT_CSV, OUTPUT_IMAGES_DIR)


if __name__ == "__main__":
    main()