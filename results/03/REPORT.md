# Movement Lab 03 · First Steps

**A short forward command started a gait that the same robot could sustain at a lower command.** From stance, +0.20 m/s produced small joint motions with both feet planted. After 0.20 s at +0.40 m/s, the expert kept alternating its feet at the lower command on all four held-out resets. Its average forward speed in the final two seconds was 0.062 m/s. The pilot learned a duration for an upstream gait. A fixed 0.60 s pulse succeeded equally often.

[Open the recorded comparison locally](replay.html) · [Protocol and decision sequence](PROTOCOL.md) · [Reproduce or audit](REPRODUCE.md)

![Forward COM travel for three matched trials, with alternating load on the soles after the short startup pulse](first-steps.png)

First held-out reset, seed 311. The shaded interval is the selected pulse. All three trials end with the same +0.20 m/s request. In the selected trial the left foot first cleared the ground at 1.215 s, 15 ms *after* the pulse ended. The contact sequence continued for the rest of the recording.

## Which controller walked?

Pollen Robotics identifies its walk teacher as run `441tzs6d`, iteration 3750. We reproduced its official v8 `alpha_walking.onnx` through the same CPU inference class, command setter, action scaling and simulated actuator used by upstream interactive playback. The export itself has `run_path=None`. The run attribution comes from upstream's lineage record. The file digest, joint order and embedded normalization give a separately checkable identity. [Teacher lineage](https://github.com/pollen-robotics/microduck_rl/blob/b02fdea4902c2b93b7d34a83a6f05da4ececb7d3/docs/velstand_policy.md) · [Official export](https://huggingface.co/pollen-robotics/microduck-policies/blob/v8/alpha_walking.onnx) · [Playback implementation](https://github.com/pollen-robotics/microduck_rl/blob/b02fdea4902c2b93b7d34a83a6f05da4ececb7d3/scripts/infer_policy.py)

| Policy family | Information and action | What its experiments established |
|---|---|---|
| Local velocity-task checkpoints 99 and 348, 00A–00C | Actor with saved observation normalizer and command inputs. Evaluated mainly at zero twist on the walk robot. | Standing and disturbance responses. These early training runs have different weights from the deployed walk teacher. |
| 01A–02A exploration | Powered position proposals, then head/flex residuals over a standing actor and a small experience-guided search. | Contact validation, stable changes of pose and partial returns. Unloading remained difficult. |
| 02B–02E recovery | An IMU-driven standing reflex, short learned joint sequences and sensed combinations of those sequences. Later work tested ambiguity in the upright signal. | Recovery improved while the feet could retain support. These controllers had no trained velocity-command interface for travel. |
| Study 03 upstream expert | 61 inputs, including gyro, projected gravity, joint displacement and velocity, previous 14 actions, and 13 twist/head/body command slots. The graph subtracts a 61-vector mean and divides by its stored scale, then runs a 512–256–128 ELU actor. Its 14 outputs offset HOME in radians. | The same frozen weights support a planted response and repeated forward steps under different command histories. |

Earlier studies motivate the controls. In particular, foot-frame displacement alone had already proved ambiguous in recovery, and measurable head articulation could occur without unloading. [00C](../00c/boundary/REPORT.md) · [01B departures](../01b/departures/REPORT.md) · [02A exploration](../02a/pilot-gpu/REPORT.md) · [02C contact study](../02c/REPORT.md) · [02E sensory study](../02e/REPORT.md)

The reproduction uses upstream's default CPU rehearsal scene, whose XML includes the curated ground-contact robot. BAM drives 14 XL330 M6 servos at 200 Hz with firmware gain 200, 7.4 V supply, 0.1 V/Nm sag, 6 V floor and the upstream friction model. The actor updates every fourth physics step. Default playback has zero added delay. A separate 20 ms condition uses its action delay buffer. Training sampled conditions including voltage and delay. These recordings describe the fixed CPU scene and its modeled contacts. [Runtime versions and weight hash](reference/runtime.json)

## How a step was counted

Each event starts with a supported sole, has at least 20 ms without a contact match, clears the floor by at least 2 mm, relocates at least 5 mm and lands. During the swing the other foot must take load and stay within 10 mm of its initial position. The landing foot must then accept load. The COM comes from the trunk subtree, which includes the entire 0.737 kg robot. All observations used for event detection were measured at 5 ms intervals on a refreshed copy of the simulator state.

A directional bout must survive 5 s, make three alternating directed placements, advance in both halves of the command window, advance at least 60 mm and travel farther along the commanded axis than across it. Attributing movement to the command also requires at least 50 mm more progress than in the matched zero-command trial. Projection uses the world axes at reset, so heading drift counts against straight travel. The criteria were fixed before testing the startup policy. [Exact thresholds](PROTOCOL.md) · [Offline audit](validation.json)

| From the same nominal reset | COM Δx / Δy after cue, mm | Qualified steps | Outcome |
|---|---:|---:|---|
| Zero twist | +0.8 / +0.1 | 0 | Small drift |
| Forward +0.20 m/s | +6.1 / +2.5 | 0 | Both soles continuously in contact after cue |
| Reverse −0.20 m/s | −4.8 / +0.8 | 0 | Small signed response |
| Left +0.12 m/s | +2.0 / +0.6 | 0 | Missed requested direction |
| Forward +0.40 m/s | +653.5 / +7.7 | 19 | Directed walking |
| Reverse −0.30 m/s | −7.5 / +3.2 | 0 | No step |
| Forward +0.40 m/s, 20 ms target delay | +728.0 / −153.5 | 15 | Directed walking with substantial rightward drift |
| Reverse −0.30 m/s, 20 ms delay | −8.3 / +3.1 | 0 | No step |
| Powered HOME | +42.5 / 0.0 | 0 | Crossed 45° tilt at 1.160 s |

The command changes at 1 s. HOME is active from reset and its displacement covers only 0.16 s after the reference time. The delayed zero control moved +0.06 mm in x. The higher command came from the upstream teacher benchmark after the initial five trials produced no steps. Its value lies within the velocity task's ±0.4 m/s training range. The CPU keyboard's forward increment handler normally caps at +0.3 m/s. The playback command setter accepts +0.4 directly. [Initiation probes](initiation) · [Velocity configuration](https://github.com/pollen-robotics/microduck_rl/blob/b02fdea4902c2b93b7d34a83a6f05da4ececb7d3/src/mjlab_microduck/tasks/microduck_velocity_env_cfg.py)

**The first support transfer.** At +0.40 m/s with default delay, the left foot broke contact at 1.210 s and landed at 1.365 s, 45.8 mm farther forward. Its lowest sole vertex cleared the floor by 7.2 mm. Mid-swing, the right foot carried 1.08 body weights. Its sole center stayed within 0.93 mm of the takeoff position. During that swing the COM moved 22.3 mm forward and 17.5 mm left toward the incoming support. By 20 ms after touchdown the left foot carried 1.18 body weights. The right foot then advanced 67.7 mm as the COM moved forward and back toward the right. All 19 qualified steps alternated. Across them, median peak clearance was 13.6 mm and median stance-foot excursion was 1.9 mm. In the final three seconds COM height varied by 5.8 mm. [Event measurements](initiation/forward-lag0.json)

**Motion that could fool a distance score.** The direct +0.20 command changed a joint by up to 0.121 rad while both feet stayed down. The HOME control moved forward during a fall. In a separate matched experiment the zero-command actor received an external +0.20 m/s velocity increment. On ordinary friction its COM advanced 2.7 mm. On a slick floor it advanced **205.7 mm while staying upright, with zero qualified steps**. The slick sham advanced 0.1 mm. Integrated load-weighted contact-point slip on slick ground was 200 and 195 mm for left and right, compared with 36 and 36 mm over the 653 mm forward walk. Some slipping coexisted with walking. Only the walking recording repeatedly relocated an airborne foot over loaded support. [Coasting controls](coast)

## What the pilot learned

The experimenter supplied the two command levels and their order. Search could change only how long the higher command lasted. Five durations from zero to one second received the same two initial-pose perturbations each. All four positive durations passed the late walking criterion on both fitting resets. The 0.20 s pulse won the declared speed-error tie-break. The fitting outcome does not locate the minimum effective duration. [Fitting table and frozen choice](pilot/selection.json)

| Held-out arm | Late successes | Total forward travel, mm (range) | Mean speed in final 2 s, m/s |
|---|---:|---:|---:|
| Direct +0.20 | 0/4 | 5–6 | −0.0001 |
| Selected 0.20 s pulse → +0.20 | 4/4 | 255–261 | 0.0618 |
| Fixed 0.60 s pulse → +0.20 | 4/4 | 299–308 | 0.0628 |
| Sustained +0.40 | 4/4 | 603–648 | 0.1621 |

All four selected-pulse trials recorded 19 steps, including nine consecutive alternating forward steps starting in the final two seconds. They cleared the matched zero-command travel margin. The pulse changed the outcome for every direct/selected pair even though their commands were identical from 1.20 to 5.00 s. The fixed-pulse control matched the selected duration's success rate and tracked the requested speed slightly more closely on average. Selection shortened the high-command interval by 0.40 s. These four pairs establish feasibility within ±0.01 rad initial joint perturbations. They provide little evidence about terrain, battery variation, other speeds or learning efficiency. [All held-out comparisons](pilot/evaluation.json)

The walk could depend on physical momentum, limb configuration, prior-action feedback, or their combination. The experiment identifies dependence on command history without isolating those mechanisms. The criterion detects a continuing gait over seconds. Stability over longer horizons remains open. Peak modeled penetration was 2.97 mm on the nominal reference walk and 3.25 mm on the delayed walk. Studies 01B/02 used a stricter 3 mm validity cutoff for recovery. Study 03 reports penetration as a diagnostic under its own declared locomotion criteria.

## Next investigation

**Which event permits a reliable handoff to the slow command?** The first held-out foot broke contact just after the selected pulse ended. Test whether contralateral loading or early roll motion can trigger the handoff sooner than a fixed timer. Compare a sensor-triggered switch with the 0.20 s timer, the 0.60 s control and direct requests, on paired unseen resets at two voltages. Keep the actor frozen. Score high-command time jointly with late alternating steps, heading drift and fall rate. A small crossing-time experiment can distinguish a useful initiation signal from elapsed time before considering a larger learning run.
