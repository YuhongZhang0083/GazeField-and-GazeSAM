# Analysis scripts

Scripts behind several figures and statistics in the paper. The input CSV
files are not included (they hold per-participant results); each script's
docstring describes the columns it expects.

| Script | Produces |
|---|---|
| `scan_comparison/analyse_scan_error.py` | H2 scan-pattern comparison: descriptives, Friedman omnibus, Holm-corrected Wilcoxon pairs, Fig. 9 panels |
| `realign7steps/analyse_realignment.py` | H3 seven-step disturbance and realignment protocol: per-task descriptives and Fig. 10 panels |
| `gaze_marker_tool/index.html`, `gaze_marker_tool/analyse_markers.py` | Scoring tool for the nine-point marker test (open `index.html` in a browser) and the error map, error scatter and per-target summary from its CSV export |
| `head_pose_traces/plot_head_traces.py` | Head yaw, pitch, roll and face-distance traces from the app's `phone_samples.json` |
| `scan_icons/make_scan_icons.py` | The scan-pattern icons used in the figures |
