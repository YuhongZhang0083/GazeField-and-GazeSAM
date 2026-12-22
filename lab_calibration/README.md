# Controlled-laboratory GazeField

The H1 pipeline (paper §3.3, §4, App. A.3, A.4): the participant sits at a chin
rest and follows a red dot that moves from the screen center along 16 rays and
back (smooth pursuit) while the Aria glasses record. The pupil centers from the
eye camera are paired with the yaw and pitch of the dot, and the adaptive-kernel
convolution turns the pairs into a dense GazeField for each eye.

## Steps

1. **Stimulus.** `interface/calibration_for_aria_v2.py` shows the 16-ray smooth
   pursuit and writes the dot position, yaw and pitch at about 60 Hz
   (`phase2_samples.csv`). `interface/calibration_for_aria_fixation_v2.py` shows
   static fixation targets on the same 16-ray layout. Neither connects to the
   glasses; record the Aria VRS file at the same time.
2. **Eye-camera timestamps.** `vrs_excel_data_time_align_1st.py` extracts the
   eye-camera frames and their DEVICE_TIME timestamps from the VRS file. Set
   `VRS_PATH`, `OUTPUT_CSV` and `OUTPUT_IMAGES_DIR` at the top of the file.
3. **Pupil centers.** Segment the pupil in the eye frames (SAM 2, as in
   `../aria_gaze_capture/pupil_sam2.py`). `merge_pupil_csv.py` joins the
   per-chunk outputs into one `summary_master_*.csv`.
4. **Labels.** `align_vrs_phases_2nd.py` aligns the stimulus samples to the
   eye-camera frames and writes one yaw/pitch label per frame
   (`*_frameyawpitch_final2.csv`). Set the paths at the top of the file.
5. **GazeField.** `adaptive_kernel_convolution_heatmaps.py --summary-csv ...
   --angles-csv ... --outdir ...` writes
   `{left,right}_adaptive_conv_grid_rawcoord.npz` and heatmaps
   (`--sigma-min`, `--sigma-max`, `--center-density-penalty` set the adaptive
   bandwidth, App. A.3).
6. **Multi-trial fusion (optional).** `asr_gaze_field_aggregate.py --trial-dir
   <trial1> --trial-dir <trial2> ...` aligns repeated trials to a common center
   and fuses them with patchwise ASR-style subspace attenuation (App. A.4).

Baselines and checks: `train_poly_gaze.py` (second-order polynomial regression
baseline, §4.3), `test_trajectory_center_detection.py` (template-center
detection on a pupil trajectory), `visualize_pupil_yaw_pitch.py`,
`convert_eye_gaze_rad_to_deg.py` (Meta MPS eye-gaze CSV from radians to
degrees). `evaluation/` holds the square and quadrant scan interfaces, the MPS
trajectory export and the per-target error heatmap.

Requirements: `numpy`, `pandas`, `matplotlib`, `opencv-python`, `PyQt6`,
and `projectaria-tools` (VRS reading).
