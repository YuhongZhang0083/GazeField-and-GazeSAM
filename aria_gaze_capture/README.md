# Aria gaze capture (Phase 2)

Real-time capture from Project Aria glasses for gaze-field generation — the eye
channel that complements the iPhone **HeadPoseDistance** protocol (which already
provides validated ground truth: a known on-screen fixation target + head pose +
face distance, sign conventions confirmed on device).

## `aria_dual_stream.py`

Streams and (optionally) records **two** synchronized Aria streams:

- **RGB world view** (`Aria RGB (world)`)
- **Eye-tracking / pupil image** (`Aria Eye (pupil)`) — the IR eye camera frame

It does no gaze/pupil inference — it only streams, previews, and records
clean, per-frame-timestamped video. Pupil segmentation and gaze-field fitting
are separate offline scripts, further down.

### Environment

Runs in the existing `aria_py311` conda env (has `aria.sdk`, `opencv`, `numpy`):

```bash
conda activate aria_py311
```

### Run

```bash
# live preview over USB (default profile5 carries both RGB + EyeTrack)
python aria_dual_stream.py --interface usb

# preview + record both streams
python aria_dual_stream.py --interface usb --record

# glasses on your Wi-Fi network (station mode)
python aria_dual_stream.py --interface wifi --device-ip 192.168.1.42 --record
```

Hotkeys in the preview windows: **`r`** toggle recording, **ESC/`q`** quit.

### Confirmed on device (2026-07-24, profile5)

- **RGB**: `1408×1408×3`, ~20 fps
- **Eye**: `480×1280` grayscale, ~20 fps — a **single stereo frame with both eyes
  side by side** (≈`480×640` per eye). Split at the horizontal midpoint for
  left/right pupil processing.

### Troubleshooting: "participant discovered" but 0 frames

Streaming starts (`StreamingState.Streaming`, "DDS participant discovered") but
`rgb=0 eye=0`. Almost always a **network path** problem, not the code/device:

- **VPN (Tailscale) hijacks the route.** `route -n get 192.168.42.129` shows
  `interface: en0` (the VPN) instead of the USB interface. Tailscale also
  breaks DHCP on the USB interface, leaving it on a `169.254.x` link-local
  address. **Fix:** turn the VPN off (System Settings → Network → VPN & Filters,
  and quit the Tailscale menu-bar app), then put the USB interface on the
  glasses' subnet:
  ```bash
  sudo ifconfig <enXXX> inet 192.168.42.2 netmask 255.255.255.0 up
  sudo route delete 192.168.42.129 2>/dev/null
  sudo route add -host 192.168.42.129 -interface <enXXX>
  route -n get 192.168.42.129 | grep interface   # -> <enXXX>, not en0
  ```
  Find `<enXXX>` with `ifconfig | grep -B4 "192.168.42\|169.254" | grep '^en'`
  (the name changes on replug — macOS spawns Aria 13, 14, 15… services).
- **Wrong profile.** `profile18` starts the manager but publishes no data on
  this device — use **`profile5`** (the default here).
- Firewall: fine to leave off; the working setup has it disabled.

### Output (per recording session)

`captures/<UTC-timestamp>/`:

| File | Contents |
|---|---|
| `rgb.mp4`, `eye.mp4` | the two streams (nominal 30 fps for playback) |
| `rgb_frames.csv`, `eye_frames.csv` | per-frame `capture_timestamp_ns` (Aria hardware clock) + host receive time — the ground truth for timing |
| `session.json` | session id + host start time + alignment note (plus the `phone` block when started from the iPhone) |

The `.mp4` fps is only nominal; **exact timing lives in the `*_frames.csv`**
(`capture_timestamp_ns`). Recording never blocks streaming — if a writer falls
behind it drops the oldest frame rather than stalling the pupil stream.

## `--phone-link`: let the iPhone drive the glasses

One press of **Start** in the HeadPoseDistance app starts both recordings, and
**Stop** ends both. This removes the manual "shared cue" that alignment used to
depend on: the phone is the session master and both halves record who they are
paired with.

```bash
python aria_dual_stream.py --interface usb --phone-link
```

Then plug the iPhone into the Mac with the USB-C cable, open the app, and turn
on **"Record Aria glasses too"** on the Instructions screen. The `r` hotkey
stays live throughout, so the operator can always take over at the Mac.

### Why the Mac has to relay

iOS gives a third-party app no way to reach the glasses: the Aria Client SDK is
desktop-only, and Meta's companion app exposes no API. So the phone commands
the Mac, and the Mac drives `aria.sdk`.

The cable carries the commands over **usbmux** — the channel Xcode already uses
to talk to an attached device, via the `/var/run/usbmuxd` socket that ships with
macOS. `phone_link.py` speaks its plist protocol directly, so there is nothing
to install (no libimobiledevice, no `brew`), nothing on Wi-Fi, and nothing to
configure on a lab machine.

One consequence: usbmux can only dial **into** the phone, so the app is the TCP
server and the Mac is the client, even though the phone gives the orders. The
Mac redials once a second until the app answers, and reconnects by itself after
an unplug.

### Two clocks, pinned

The app pings the relay every 10 s. Over the cable the round trip is a couple of
milliseconds, so the offset between the phone and Mac clocks is known to well
under a frame — far tighter than a manual cue could ever be. Both sides record
it, so alignment needs no guesswork:

- `session.json` gains a `phone` block: the iPhone `session_id`, the recording
  mode, `clock_offset_s`, and `clock_rtt_s`.
- The iPhone JSON export gains `ariaSession` (the capture directory name),
  `ariaClockOffsetSeconds`, and `ariaClockRTTSeconds`.

Convert phone sample times to host time with
`host = timestamp_unix + clock_offset_s`, then to Aria hardware time via
`*_frames.csv`.

### Behaviour worth knowing

- **Recording refuses to start if the glasses do not confirm.** A phone session
  with no matching eye data is dead weight, so the app fails loudly at the
  start rather than silently producing an unusable half.
- **Stop always stops the phone recording**, even if the relay is unreachable —
  a link problem must never cost samples already captured.
- **If the cable drops mid-recording**, the relay closes out the Aria capture
  after `--phone-link-grace` seconds (default 10) instead of leaving the
  glasses recording unattended. A brief hiccup inside the grace period is
  survivable.

### On-device VRS is deliberately not exposed

The phone commands the **host-side** capture only. Starting the glasses' own
VRS recording is what wedges the streaming pipeline into the 0-frames failure
described above — the script already clears a lingering on-device recording at
startup for exactly that reason. Adding a phone button for it would re-trigger
a known bug, so it is left out.

## Gaze field from a paired recording — all on the Mac

The phone drives the *recording*; the Mac does the analysis. One command:

```bash
python gazefield_run.py captures/<session>
```

It chains five modules and opens the results:

| Module | Does |
|---|---|
| `gaze_labels.py` | head poses → per-eye ground-truth (yaw, pitch) |
| `pupil_sam2.py` | `eye.mp4` → pupil centre, **area**, and fitted ellipse — SAM 2 end to end |
| `pupil_trajectory.py` | annotated video + trajectory and area plots |
| `gaze_field.py` | joins the two on the synced clocks, runs the adaptive convolution |

No manual export step: `aria_dual_stream.py --phone-link` writes the phone's
head poses to `phone_samples.json` in the session directory as soon as the app
uploads them, so a capture folder is self-contained.

### Pupil tracking with SAM 2

`pupil_sam2.py` uses SAM 2's video predictor on the Apple GPU (MPS). Its memory
bank means a pupil prompted once is *tracked* rather than re-detected each
frame, and its mask is what makes pupil **area** meaningful instead of a
bounding-box proxy.

### Losing the pupil, and getting it back

SAM 2 propagates from one prompt and never questions it. When the pupil leaves
the frame at a gaze extreme or the lid closes over it, the memory keeps matching
*something* — usually a dark patch of iris or lash — and then tracks that for the
rest of the clip. There is no error and no gap, just confident wrong numbers. On
a real recording the right eye was lost by frame 300 and never recovered while
the left had locked onto a smudge, both reported as valid.

Every frame is therefore checked, and after a few consecutive failures the pupil
is re-detected and SAM 2 re-prompted at that frame, which repairs its memory too.
Lost stretches are simply absent rather than filled with whatever was being
followed. On the clip above this took the left eye from 83% to **99%** of frames
tracked and recovered the right eye's second half entirely.

**The acceptance test is deliberately not the seeding test.** Seeding must pick
the pupil out of a whole eye, so it can demand a clean round blob; tracking only
needs to notice the tracker has wandered onto something that is not a pupil.
Using the strict test per frame rejected every clipped pupil and cost the
more-occluded eye a third of its data — the same mistake as the shape-based
validity gates, in a new place. What separates a pupil from a lash is that it is
markedly *darker than the ring around it*; shape stops discriminating the moment
a lid is involved.

Seeding is SAM 2 too: its automatic mask generator proposes every region in the
first frame, and the one per eye that is dark, round, and the right size wins.
That keeps the seed and the tracking sharing one notion of the pupil boundary,
and it measures the radius for the box prompt instead of you guessing. On real
footage it placed the seed ~15 px closer to the true centre than the old FastSAM
detector did.

Three things were established by measurement rather than assumption:

- **Run at `--image-size 1024`, despite being ~7x slower.** At 512 the mask of a
  circular pupil comes back **80 x 40 px** instead of 55 x 54 — about 2:1
  distortion — while its *centre* stays accurate to 0.3 px. A centre-only
  benchmark passes it and the area and ellipse are ruined. Use `--stride` to
  trade time honestly instead.
- **Prompt with a box, not a point.** A point in the middle of an eye is an
  equally good prompt for the pupil, the iris, or the whole eye; SAM 2 picked
  the iris (area 7884 px against a true pupil area of 2124). `--pupil-radius`
  sizes the box.
- **The validity band has to be two-sided.** An occluding eyelid does not
  necessarily shrink the mask — with a synthetic lid the mask absorbed it and
  the area nearly *doubled*. A one-sided "did it collapse" check passed every
  blink frame.

Validated on synthetic footage: **0.28 px mean centre error, area within 1.8%,
aspect 1.01 on a circle, all blink frames flagged.**

### What real footage changed: gate on trajectory, not mask shape

The first version rejected frames on pupil area and ellipse aspect, reasoning
that a clipped or squashed mask is not a pupil. Checked against a real
300-frame clip, that was wrong in both directions.

A partially occluded pupil still yields an accurate centre — fitting an ellipse
to the visible arc recovers the full circle, which is what ellipse fitting is
for. Measuring each frame's deviation from where its neighbours place it:

| | median deviation from the trajectory |
|---|---|
| frames the old gates kept | 0.58 px |
| frames the old gates rejected | **0.55 px** |
| heavily clipped masks (aspect > 4) | 0.66 px |

Indistinguishable. And the single worst outlier — 26 px off the trajectory — was
in the *accepted* set. The old gates discarded a third of the usable data while
missing the actual errors.

So the primary gate is now `--max-deviation-px`: **does this centre sit where
its neighbours say it should?** Pupil motion is smooth at 20 fps, so a centre
that jumps is wrong whatever the mask looked like, and one that follows the
trajectory is right however clipped the pupil was. Area and aspect survive only
as loose guards against the mask latching onto something else.

On the real clip this took the usable frames from 161 to **249** of 300 on the
left and 203 to **277** on the right, with only 7 and 6 frames rejected as
genuinely off-trajectory.

The remaining `shape` rejections (44 left, 17 right) are probably still
conservative — raise `--max-aspect` if you want them back.


Setup:

```bash
./models/download.sh small          # 176 MB checkpoint
pip install -e third_party/sam2 --no-deps
```

Both are gitignored. Note this environment has two OpenMP runtimes linked in, so
anything importing torch needs `KMP_DUPLICATE_LIB_OK=TRUE` — the scripts set it
themselves.

### The labels are not the negated head rotation

The obvious label, `-(head yaw, pitch)`, is wrong: the eye does not sit at the
head's rotation centre, so holding a *near* dot fixated needs a different
rotation than the head performed. At 35 cm that error runs to about 5.8° at 30°
of head yaw and grows smoothly with pose — it would warp the fitted map rather
than just add noise.

`gaze_labels.py` computes the direction from each eye to the dot in head
coordinates instead, which needs no neck model because ARKit measures where the
head actually is every frame.

**The two eyes get different labels.** Each converges on the dot at its own
angle — about ±6.3° at 35 cm. The reference dataset could ignore this: at a
fixed 45 cm it was a constant ±4.7° that each eye's map absorbed. Here the
distance varies over a session, swinging vergence from ±7.6° at 30 cm to ±3.4°
at 60 cm, which cannot be absorbed. Pass `--cyclopean` to reproduce the old
convention when comparing against the reference maps directly.

### Three clocks

    iPhone sample    timestamp_unix  + ariaClockOffsetSeconds  -> host clock
    Aria eye frame   capture_timestamp_ns + fitted offset      -> host clock

The Aria hardware clock is anchored to the host by a **median** fit against
`host_recv_unix_s`, since arrival times are jittery while capture timestamps are
not. Frames that cannot be matched within 30 ms are dropped rather than paired
with a pose from a different part of the sweep.

One bias remains: `host_recv_unix_s` is when a frame *arrived*, so the anchor
carries the streaming latency. It is roughly constant; `--gaze-field-latency-ms`
subtracts it once measured. It matters — at a 100°/s sweep, 80 ms of unmodelled
latency is 8° of yaw error, and because every frame still finds a match, nothing
warns you.

### Reproducibility note

The reference maps in `realtime_hu/gazefield/` **cannot be regenerated from
their own stored samples**: their sigma/penalty settings were never recorded, and
no combination tried reproduces them to better than ~2°. The grid geometry and
hull mask do reproduce exactly, so this is a parameter gap, not an algorithmic
one. Every map this pipeline writes records its own parameters in
`gazefield.json` so the same gap cannot recur.

### Tests

```bash
python3 -m unittest test_phone_link test_gaze_labels test_gaze_field -v
```

The link tests run the real reader thread over a socketpair, so framing, the
inline ping answer, and the command queue are all genuinely exercised; the
usbmux tests run against the live daemon.

## Next steps

1. ~~**Sync to the iPhone protocol**~~ — done by `--phone-link` above: one
   Start drives both recordings, and each side records the other's session ID
   plus the measured clock offset. What remains is the offline join: walk
   `*_frames.csv` against the iPhone CSV to attach a fixation target, head
   pose, and distance to every eye frame.
2. ~~**Pupil extraction**~~ — done by `pupil_sam2.py`: SAM 2 segments and
   tracks both pupils, giving centre, area, and a fitted ellipse per frame.
3. **Gaze-target grid** — extend the iPhone protocol from centre-only fixation
   to a screen grid so the dataset spans the gaze field, not one point.
4. **Fit the gaze field** — map `(pupil, head pose, distance) → screen point`.
