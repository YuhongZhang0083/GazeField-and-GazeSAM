# Single-point calibration baselines

## `single_point_calibration.py`

A full-screen desktop interface (PyQt6) for the single-point baselines compared
with GazeField in the paper. It has two modes.

| Mode | What the participant does | What it is for |
|---|---|---|
| `offset` | Keeps the head still and fixates one centre dot for 3 s | One-point offset correction of an existing mapping, e.g. after each H3 disturbance |
| `calibme` | Fixates the centre of one ArUco marker and moves the head in a spiral; SPACE to start, SPACE when finished | CalibMe-style collection (Santini et al., CHI 2017); labels come from the marker in the Aria RGB video |

Both modes can be followed by a 3 x 3 validation grid (on by default).

Like `lab_calibration/interface/calibration_for_aria_fixation_v2.py`, the
program only shows stimuli and logs what was on screen and when. It does not
connect to the glasses. Record the Aria streams separately on the same computer
and align by `timestamp_unix`.

### Run

```bash
pip install PyQt6 opencv-contrib-python   # OpenCV (cv2.aruco) is only needed for the test

python single_point_calibration.py                 # start dialog
python single_point_calibration.py --mode offset  --participant P01 --condition task1_rep1
python single_point_calibration.py --mode calibme --participant P01 --no-validation
python single_point_calibration.py --help          # all options
```

Keys: **SPACE** start / finish the marker collection / next block, **R** restart
the running block, **ESC** quit.

One run of the program can hold several blocks. After a block, SPACE asks for
the condition label of the next one (for example `task1_rep1`, `task1_rep2`),
so the offset correction can be repeated after every disturbance without
restarting.

### Defaults

- Screen 64.45 x 40.32 cm at 45 cm, the same as the existing fixation interface.
  Change them in the start dialog or with `--screen-width-cm`,
  `--screen-height-cm`, `--distance-cm`.
- Offset mode: 1 s "get ready", then 3 s recorded centre fixation
  (`--fixation-seconds`). The dot is blue, and red while recording.
- Validation grid: nine dots spanning the whole screen (`--grid-layout screen`,
  the default). The outer rows and columns sit just inside the corner tags
  (212 px from each edge with the default tags; set another distance with
  `--grid-inset-px`), the middle row and column at the screen centre. Yaw and
  pitch of each dot are computed from its position and the viewing distance
  and written to `targets.csv`. `--grid-layout angle` gives the earlier grid at
  0 and +-10 deg (`--grid-yaw-deg`, `--grid-pitch-deg`). 1.5 s per dot with a
  0.3 s gap, in row order (`--validation-order random` to shuffle).
- Marker: ArUco `DICT_4X4_250` id 128, 6 cm outer size (`--marker-size-cm`),
  black border two cells wide (`--marker-border-bits`).
- Corner AprilTags: `tag36h11` ids 0, 1, 2, 3 at top-left, top-right,
  bottom-right, bottom-left, 120 px with a 16 px quiet zone and a 20 px margin
  (`--tag-size-px`, `--tag-quiet-px`, `--tag-margin-px`). Same family, ids and
  corner order as `fastsam_real_time_inference/screen_dense_grid_apriltag_display.py`,
  at half its size.
  `--no-corner-tags` hides them.

The program refuses to start if a target or the marker would be off screen or
would overlap a corner tag, and says which option to change.

### The marker

CalibMe used marker 128 of `DICT_4X4_250` and "increased the size of the black
marker border from the default size". The paper does not give the new width, so
two cells is an assumption here; change it with `--marker-border-bits`.

When detecting the marker, set the detector's border width to the same value:

```python
params = cv2.aruco.DetectorParameters()
params.markerBorderBits = 2          # "marker.border_bits" in session.json
```

With OpenCV's default (1) the marker is still found in clean images, but less
often once the image is small, rotated and blurred: 192 of 300 simulated views,
against 292 of 300 with the matching setting.

The centre of marker 128 is the corner where a white cell meets the white
2 x 2 block, so it is a natural point to fixate. No extra dot is drawn on it.

### Output

`calibration_results/<participant>/<date_time>_<mode>/`

| File | Contents |
|---|---|
| `session.json` | Settings, screen size in px and cm, viewing distance, corner-tag and marker positions (corners and centres in px), targets, list of blocks |
| `targets.csv` | One row per target: index, kind, label (`CENTER`, `MARKER`, `R1C1`..`R3C3`), position in px and cm, yaw and pitch |
| `samples.csv` | About 60 Hz while a recorded phase runs: `timestamp_iso`, `timestamp_unix`, block, condition, phase, target, position, `elapsed_ms` |
| `events.csv` | One row per recorded interval: start and end (ISO and Unix), measured duration, `completed` or `aborted` |

Recorded phases are `offset_fixation`, `marker_collection` and
`validation_fixation`. The "get ready" second and the gaps are not logged as
samples.

Coordinates: pixels from the top-left of the window; cm from the screen centre
with x to the right and y up; yaw = atan(x / distance), pitch = atan(y /
distance), as in the existing interface.

A timed interval ends on the first 16 ms tick after its planned duration, so its
measured duration can exceed the plan by up to about 16 ms. `events.csv` holds
the measured value.

### Using the offset block

`events.csv` gives the start and end of the `offset_fixation` interval. Take the
gaze predicted by the existing mapping inside that interval (dropping the first
few hundred ms), subtract the target direction (0, 0 for the centre dot), and
apply the mean difference as a constant offset. The validation intervals that
follow are then scored with and without the offset. This analysis is not part
of this folder yet.

### Test

```bash
QT_QPA_PLATFORM=offscreen python test_single_point_calibration.py
```

It checks that the embedded marker patterns equal OpenCV's dictionaries, runs
one block of each mode without key presses, checks the logs, and confirms that
OpenCV detects marker 128 and the four AprilTags in the rendered screen at the
positions written to `session.json`, also after the screen is shrunk, tilted
and blurred. It needs `opencv-contrib-python` (for `cv2.aruco`).

The test runs without a display, so it does not cover full-screen behaviour or
key focus on macOS. Try one block of each mode on the experiment screen before
the first participant.
