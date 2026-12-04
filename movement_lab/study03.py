"""Record the official walk expert in its native CPU playback implementation."""
import argparse
from collections import defaultdict
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import subprocess
import time

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

from movement_lab.gait03 import DT, analyze

REV = 'b02fdea4902c2b93b7d34a83a6f05da4ececb7d3'
WEIGHTS = 'e36332d383997d51401897734cd3e79cf5038406feddb18b4d57ecfb141daa6c'
SOURCE = 'https://huggingface.co/pollen-robotics/microduck-policies/resolve/v8/alpha_walking.onnx'
REFERENCE = {'forward': (.2, 0), 'reverse': (-.2, 0), 'left': (0, .12),
             'zero': (0, 0), 'home': (0, 0)}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def load_runtime(upstream, weights):
    git = ['git', '--no-optional-locks', '-C', str(upstream)]
    if (subprocess.check_output(git + ['rev-parse', 'HEAD'], text=True).strip() != REV or
            subprocess.check_output(git + ['status', '--porcelain'])):
        raise ValueError(f'Require clean upstream at {REV}')
    if sha(weights) != WEIGHTS:
        raise ValueError('Require official v8 alpha_walking.onnx')
    spec = importlib.util.spec_from_file_location('upstream_infer', upstream / 'scripts/infer_policy.py')
    playback = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(playback)
    return playback


class Recorder:
    def __init__(self, model, data):
        self.model, self.live = model, data
        self.aux = mujoco.MjData(model)
        self.trunk = model.body('trunk_base').id
        self.floor = model.geom('floor').id
        self.feet = [model.geom(f'{s}_foot_collision').id for s in ('left', 'right')]
        self.body = model.geom_bodyid[self.feet]
        self.weight = model.body_subtreemass[self.trunk] * -model.opt.gravity[2]
        self.hulls = []
        for g in self.feet:
            mesh = model.geom_dataid[g]
            a = model.mesh_vertadr[mesh]
            v = model.mesh_vert[a:a + model.mesh_vertnum[mesh]]
            self.hulls.append(v[ConvexHull(v).vertices])
        self.rows = defaultdict(list)

    def sample(self, obs, raw, target):
        m, d = self.model, self.aux
        mujoco.mj_copyData(d, m, self.live)
        mujoco.mj_forward(m, d)
        load, slip, found = np.zeros(2), np.zeros(2), np.zeros(2, dtype=bool)
        nonfoot, pen = False, 0.
        vel = np.zeros((2, 6))
        for side, body in enumerate(self.body):
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, body, vel[side], 0)
        for i, contact in enumerate(d.contact):
            if self.floor not in contact.geom:
                continue
            g = contact.geom2 if contact.geom1 == self.floor else contact.geom1
            pen = max(pen, -contact.dist)
            if g not in self.feet:
                nonfoot = True
                continue
            s = self.feet.index(g)
            found[s] = True
            f = np.zeros(6)
            mujoco.mj_contactForce(m, d, i, f)
            load[s] += f[0]
            # mjOBJ_BODY velocity is centered on the body's inertial frame.
            offset = contact.pos - d.xipos[self.body[s]]
            velocity = vel[s, 3:] + np.cross(vel[s, :3], offset)
            slip[s] += f[0] * np.linalg.norm(velocity[:2])
        slip = np.divide(slip, load, out=np.zeros(2), where=load >= .15*self.weight)
        clearance = [np.min(v @ d.geom_xmat[g].reshape(3, 3)[2] + d.geom_xpos[g, 2])
                     for g, v in zip(self.feet, self.hulls)]
        tilt = np.degrees(np.arccos(np.clip(d.xmat[self.trunk, 8], -1, 1)))
        for key, value in dict(time_s=d.time, obs=obs, action=raw, target=target,
                               qpos=d.qpos, qvel=d.qvel, xpos=d.xpos, com=d.subtree_com[self.trunk],
                               sole=d.geom_xpos[self.feet], clearance=clearance, found=found,
                               load_bw=load/self.weight, slip_m_s=slip, tilt_deg=tilt,
                               nonfoot=nonfoot, penetration=pen).items():
            self.rows[key].append(np.copy(value))
        return nonfoot or tilt > 45 or d.qpos[2] < .085 or not np.isfinite(d.qpos).all()


def run_trial(playback, upstream, weights, cmd, *, home=False, voltage=7.4, seed=None, lag=0, pulse_ticks=0, push=None, slippery=False):
    bam = playback.load_bam_model(playback.BAM_KP_FW, voltage, None)
    m, d, ctrl, names = playback.load_mujoco_with_bam(
        str(upstream / playback.MICRODUCK_XML), bam, DT, .1, playback.BAM_VIN_MIN)
    p = playback.PolicyInference(m, d, str(weights), bam_ctrl=ctrl, use_projected_gravity=True,
                                 new_cmd_obs=True, delay_min_lag=lag, delay_max_lag=lag)
    meta = p.walking_session.get_modelmeta().custom_metadata_map
    if names != meta['joint_names'].split(',') or p.get_observations().shape != (61,):
        raise ValueError('Upstream joint/observation contract mismatch')
    d.qpos[:7] = [0, 0, .125, 1, 0, 0, 0]
    jitter = 0 if seed is None else np.random.default_rng(seed).uniform(-.01, .01, 14)
    d.qpos[p.joint_qpos_indices] = p.default_pose + jitter
    ctrl.reset(d.qpos)
    p.set_position_targets(p.default_pose)
    p.set_vel_cmd()
    mujoco.mj_forward(m, d)
    recorder = Recorder(m, d)
    initial = d.qpos.copy()
    for k in range(250):
        if k == 50:
            if push is not None:
                if slippery:
                    m.geom_friction[[recorder.floor, *recorder.feet], 0] = .01
                d.qvel[0] += push
                mujoco.mj_forward(m, d)
            p.set_vel_cmd(*((.4, 0.) if pulse_ticks else cmd))
        if pulse_ticks and k == 50 + pulse_ticks:
            p.set_vel_cmd(*cmd)
        obs = p.get_observations()
        raw = np.zeros(14) if home else p.infer()
        p.apply_action(raw)
        stop = False
        for _ in range(4):
            ctrl.update()
            mujoco.mj_step(m, d)
            stop = recorder.sample(obs, raw, ctrl.q_target)
            if stop:
                break
        if stop:
            break
    arrays = {key: np.asarray(values) for key, values in recorder.rows.items()}
    info = dict(body_parent=m.body_parentid.tolist(), body_names=[m.body(i).name for i in range(m.nbody)],
                foot_body=recorder.body.tolist(), initial_qpos=initial.tolist(),
                mass_kg=float(m.body_subtreemass[recorder.trunk]), onnx_metadata=meta)
    return arrays, info


def record(out, label, playback, args, target, cmd, **kwargs):
    start = time.monotonic()
    rec, info = run_trial(playback, args.upstream, args.weights, cmd, **kwargs)
    path = out / f'{label}.npz'
    np.savez_compressed(path, **rec)
    result = dict(label=label, target_xy=target, command_xy=cmd, condition=kwargs,
                  wall_s=time.monotonic()-start, sha256=sha(path), **info, **analyze(rec, target))
    write_json(out / f'{label}.json', result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=('reference', 'initiation', 'pilot', 'coast'))
    p.add_argument('--out', type=Path, required=True, help='new directory for this phase')
    p.add_argument('--upstream', type=Path, default=Path.home()/'microduck_rl')
    p.add_argument('--weights', type=Path, default=Path('.cache/study03-alpha-walking.onnx'))
    args = p.parse_args()
    runtime = load_runtime(args.upstream, args.weights)
    args.out.mkdir(parents=True, exist_ok=False)
    versions = {n: importlib.metadata.version(n) for n in
                ('numpy','scipy','mujoco','better-actuator-models','onnxruntime')}
    write_json(args.out/'runtime.json', dict(upstream=REV, weights_url=SOURCE, sha256=WEIGHTS,
                                             versions=versions))
    if args.phase == 'reference':
        for label, cmd in REFERENCE.items():
            record(args.out, label, runtime, args, cmd, cmd, home=label=='home')
    elif args.phase == 'initiation':
        for lag in (0, 1):
            for name, vx in [('forward', .4), ('reverse', -.3), ('zero', 0.)]:
                cmd = (vx, 0.)
                record(args.out, f'{name}-lag{lag}', runtime, args, cmd, cmd, lag=lag)
    elif args.phase == 'coast':
        for friction, slippery in [('ordinary', False), ('slick', True)]:
            for treatment, push in [('sham', 0.), ('push', .2)]:
                record(args.out, f'{friction}-{treatment}', runtime, args, (.2, 0.), (0., 0.),
                       push=push, slippery=slippery)
    else:
        from movement_lab.pilot03 import pilot
        pilot(args, runtime)


if __name__ == '__main__':
    main()
