# Reproduce First Steps locally

Open `results/03/replay.html` in a browser. It contains twelve measured trajectories, synchronized controls, camera views and full-rate contact strips. The first test seed is shown for each pilot arm. The NPZ files contain every trial, including failures. The browser reads only embedded samples. Running the Python simulator below creates fresh trajectories.

## Audit the published evidence

Run these commands from the Movement Lab repository root. The saved-record audit requires Python and NumPy. The optional weight and resimulation checks further below use the upstream environment.

```bash
python -m movement_lab.validate03 results/03
python -m unittest discover -s tests -p test_steps03.py -v
```

The audit checks the expected matrix, hashes, shared pre-command arrays, actual command slots, previous actions, offset and delay mapping, sample times, physical outcomes, frozen selection, held-out measurements and the replay against its source arrays. The optional weight check also runs the actual ONNX on saved observations. The two resimulations in the published audit reproduced every saved array exactly on this host. [Recorded verification](validation.json)

## Runtime and inputs

The study used the already installed upstream environment on Linux x86-64, Python 3.12.3, MuJoCo 3.10.0, ONNX Runtime 1.24.4, NumPy 2.4.1 and SciPy 1.18.0. BAM was installed from Rhoban commit `62bd8ce12154340be97e06f7f41a0ca8f116d967`. The simulator runs locally on CPU. A clean upstream checkout at the following revision supplies code, default scene, robot assets and dependency lock. If preparing a fresh environment, clone to a **new** directory and use upstream's locked installation.

```bash
UP="$HOME/microduck_rl"
# Fresh installation only, in an unused directory
git clone https://github.com/pollen-robotics/microduck_rl.git "$UP"
git -C "$UP" checkout --detach b02fdea4902c2b93b7d34a83a6f05da4ececb7d3
uv sync --project "$UP" --frozen --python 3.12
```

Obtain the official v8 walk export for local use when network access is approved, or supply an existing copy. The recorder rejects a different hash. Local model_99.pt and model_348.pt are different policies.

```bash
mkdir -p .cache
W="$PWD/.cache/study03-alpha-walking.onnx"
curl -fL https://huggingface.co/pollen-robotics/microduck-policies/resolve/v8/alpha_walking.onnx -o "$W"
echo "e36332d383997d51401897734cd3e79cf5038406feddb18b4d57ecfb141daa6c  $W" | sha256sum -c -
```

Pollen Robotics supplies the policy and Microduck robot. Its code and MJCF are Apache-2.0 and its STL assets are CC BY-NC-SA 4.0. This branch distributes measurement arrays and schematic body-frame connections. The weight file, meshes and compiled robot stay local. [Upstream code license](https://github.com/pollen-robotics/microduck_rl/blob/b02fdea4902c2b93b7d34a83a6f05da4ececb7d3/LICENSE) · [Upstream asset terms](https://github.com/pollen-robotics/microduck_rl/blob/b02fdea4902c2b93b7d34a83a6f05da4ececb7d3/LICENSE-MODELS.md)

## Fresh experiment

```bash
UP="$HOME/microduck_rl"
PY="$UP/.venv/bin/python"
W="$PWD/.cache/study03-alpha-walking.onnx"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
OUT=results/03-reproduction
for phase in reference initiation pilot coast; do
    "$PY" -m movement_lab.study03 "$phase" --upstream "$UP" --weights "$W" --out "$OUT/$phase" || break
done
"$PY" -m movement_lab.replay03 "$OUT" "$OUT/replay.html"
"$PY" -m movement_lab.figure03 "$OUT" "$OUT/first-steps.png"
"$PY" -m movement_lab.validate03 "$OUT" --weights "$W" --resimulate "$UP"
```

Choose a new output root. Each phase refuses an existing directory, so a failed or interrupted attempt retains its completed records. The pilot writes its frozen selection before reading any held-out outcome. `--resimulate` runs two additional verification episodes. For a CPU-only audit of the published results with weight replay and fresh physics, substitute `results/03` for the validator's root above.

| Phase | Unique trials | Simulated seconds | Recorded wall seconds |
|---|---:|---:|---:|
| Reference | 5 | 21.16 | 6.3 |
| Initiation probes | 6 | 30 | 9.3 |
| Pilot fitting + held out | 10 + 20 | 150 | 40.2 |
| Sliding controls | 4 | 20 | 6.4 |

One local process ran each phase sequentially. Wall times include model/session construction and recording; startup, figure production and audits are additional. The first reference process was interrupted by a host restart before it produced a trial. All five reference trials were subsequently recorded. The full scientific matrix comprises 44,232 physics endpoints. No larger training run was launched.

## Record conventions

- Each NPZ row follows one 5 ms integration. `qpos`, `qvel`, body origins (`xpos`), whole-robot COM, sole-mesh frame centers, minimum sole clearance, tilt and contact measurements use SI units except `tilt_deg`. Endpoint kinematics and forces are refreshed on a private MuJoCo data copy. The live actor follows upstream playback timing.
- `obs` is the raw 61-vector measured before the actor update. `action` is the output before target delay. `target` is the applied position target. All three are held over the four physics rows that follow the action. Normalization occurs inside the unchanged ONNX graph. The head and body command slots are zero throughout.
- `found` is a sole/floor contact match. `load_bw` sums normal contact forces per foot and divides by robot weight. `slip_m_s` is load-weighted horizontal material-point speed at instantaneous floor contacts, per foot when carrying ≥0.15 body weights. Its time integral counts rocking/sliding motion at those contacts, and is an endpoint approximation. `penetration` records the deepest floor contact in metres.
- Every trial JSON identifies its initial state, commanded condition, target axis, recorded file hash, body ordering, event times and both halves of COM travel. `bout` is the within-trajectory mechanical test. The cross-trial directional attribution is in `validation.json`. The coasting controls have a +x *analysis* axis and an actual zero twist.
- Replay downsampling retains every fourth endpoint and the terminal frame. Trial time and outcome freeze at a safety stop while the comparison clock continues. Seed variation is restricted to initial joint positions in the pilot. The deterministic nominal reference repeat checks reproducibility.

The local Chromium check exercised six presets, three cameras, four scrub times, manual selection, the early-stop label, play/pause and restart. The historical test discovery process was interrupted during the upstream config test. The remaining tests ran in batches. A legacy fixture module required discovery from the tests directory and passed there. All 147 discovered tests, including the three Study 03 regressions, were covered across those runs.
