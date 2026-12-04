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

## Initiation probes, declared after the five reference trials

All three nominal twist inputs left both feet in contact. Upstream reports
walking at +0.4 m/s in its teacher benchmark. Its actuator training config
also includes 3–6 physics ticks of delay. Test +0.4, −0.3 and zero with
either default playback or its one-policy-period delay (20 ms = four physics
ticks). Six deterministic trials with the same cue and thresholds. The
stronger commands and delay are diagnostic factors. Repeating zero at lag
zero checks recorder determinism. Cap this stage at 30 simulated seconds.

## Startup-pulse feasibility pilot, fixed after initiation probes

At +0.4 m/s the teacher starts alternating. At +0.2 m/s from stance it stays
planted. Can a brief higher command access a slow walking behavior that
persists after the pulse? Use the same actor, actuator, cue and plant as
the lag-zero reference. Change only the number of 20 ms command periods at
+0.4, then request +0.2 until 5 s. The experimenter supplies this command
family. Experience selects one duration; gait generation is inherited.

Search 0, 10, 20, 40 and 50 periods on paired reset seeds 301 and 302 (uniform
±0.01 rad per joint around HOME). Select once by most late successes, then
smallest mean absolute error to the requested +0.20 m/s in the final 2 s
(assign 1 m/s error to early stops), then shortest pulse. Late success requires
the predeclared bout, ≥3 successive directed alternating steps taking off at
or after 3 s, and ≥80 mm forward COM travel during [3,5] s. This last interval
starts ≥1 s after even the longest pulse. A short transient cannot pass.

Freeze the winner, evaluate on reset seeds 311–314 against direct +0.2,
constant +0.4 and a prespecified 0.60 s pulse with the identical final request.
Include zero command for paired drift; require the 50 mm drift-adjusted travel
margin as well for held-out success. Deterministic duplicate arms may reuse
identical records, explicitly labelled. Feasibility requires ≥3/4 late successes
and ≥2 more than direct. Compare the fixed pulse separately to judge the
value of selecting duration. No optimization on held-out data. These are
four local initial-pose perturbations, not independent trained policies.

One CPU process, 10 fitting trials + at most 20 test trials of 5 s each
(≤30,000 physics steps), with a 180 s wall-time launch cutoff. Every trial
and endpoint remains inspectable. No larger run is scheduled.

## Sliding control for the displacement measure

After selection, run a separate 2×2 physics diagnostic. At 1 s leave the
walking actor's command at zero. Add either 0 or +0.20 m/s to world-x root
velocity (the 00B intervention). Keep ordinary contact friction or change
floor and sole sliding coefficients to 0.01 at that same instant. Apply the
same forward refresh in all four cells. Four 5 s trials, identical prefix,
no learning or selection. Score mechanical travel against +x to test false
positives, and retain the actual zero command in every record. This constructed
low-friction condition isolates externally driven coasting in simulation.
