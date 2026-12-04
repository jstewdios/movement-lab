# Study 03 · First Steps

## Reference experiment, fixed before rollout

Use the walk teacher identified by upstream, v8 alpha_walking.onnx, in the
unmodified CPU playback implementation at b02fdea4902c2b93b7d34a83a6f05da4ececb7d3.
Use its default flat scene, initial pose, 7.4 V, sag 0.1, BAM and no optional
delay, projected gravity, unified commands and action scale 1. Nominal reset
is deterministic. Start every actor at zero command. At 1 s change body-frame
twist to zero, +0.20 or −0.20 m/s forward, or +0.12 m/s left. Stop at 5 s or
first physical failure. Include one powered HOME hold from the identical reset.
Budget five trials, one local CPU process. Exact repeats test determinism only.

## Operational definitions

Analyze whole-body mass-weighted COM and bilateral sole geometry in world
coordinates, with x forward and y left at reset. Record at 200 Hz. Reject
travel on any non-foot floor contact, nonfinite state, >45° trunk tilt or
>40 mm root-height loss from spawn. Report maximum penetration separately,
including landing. Walk-scene conclusions apply only to modeled collisions.

A step is a completed contact → flight → contact on one sole after the cue.
Require two consecutive contact samples before and after, at least four
absent samples (20 ms), minimum-vertex clearance peaking at ≥2 mm, a ≥5 mm
planar change in the sole mesh-center position from takeoff to landing, and
load ≥15% body weight on the opposite foot for ≥80% of flight samples.
Require the opposite sole center to stay within 10 mm of its takeoff location
through landing, and the landing foot to accept ≥15% body weight within 40 ms.
This permits rocking and is conservative about short swings. A moving foot
frame in persistent contact cannot score. Report continuous loaded contact-point
slip as a separate diagnostic.

A successful commanded bout completes 5 s upright, with at least three
successive alternating qualified steps, positive displacement along the
requested world axis in both halves of [1,5] s, total along-axis COM travel
≥60 mm and absolute cross-axis travel smaller than along-axis travel.
Require ≥3 of the alternating steps to land farther along the requested
axis (≥5 mm each). The zero trial supplies a drift comparator. Directional
attribution additionally requires the commanded bout to exceed matched
zero-command travel projected on that axis by ≥50 mm. Sliding, a falling
endpoint, or a single transient cannot satisfy these criteria. These are
study-specific thresholds, not a general definition of animal gait.
