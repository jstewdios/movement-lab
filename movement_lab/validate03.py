"""Audit saved trajectories, matched interventions, selection and replay offline."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from movement_lab.gait03 import analyze, CUE, DT
from movement_lab.pilot03 import choose, DURATIONS, late, TEST, TRAIN
from movement_lab.replay03 import build


def read(path):
    return json.loads(path.read_text())


def require(value, message):
    if not value:
        raise ValueError(message)


def check_trial(path, label, cmd, seed, ticks, lag, home, expected_target, prefix, policy):
    j = read(path / (label+'.json'))
    record = path / (label+'.npz')
    require(hashlib.sha256(record.read_bytes()).hexdigest() == j['sha256'], f'{record}: SHA256')
    require(j['label'] == label and j['command_xy'] == list(cmd) and
            j['target_xy'] == list(expected_target), f'{label}: intervention')
    condition = j['condition']
    require(condition.get('seed') == seed and condition.get('pulse_ticks', 0) == ticks and
            condition.get('lag', 0) == lag and condition.get('home', False) == home,
            f'{label}: conditions')
    with np.load(record) as archive:
        r = dict(archive)
    n = len(r['time_s'])
    require(0 < n <= 1000 and all(len(v) == n and np.isfinite(v).all() for v in r.values()),
            f'{label}: finite synchronized frames')
    np.testing.assert_allclose(r['time_s'], np.arange(1,n+1)*DT, atol=1e-12, rtol=0)
    expected = np.zeros((n,13), dtype=np.float32)
    expected[CUE:, :2] = cmd
    expected[CUE:CUE+4*ticks, 0] = .4
    np.testing.assert_array_equal(r['obs'][:,48:], expected)
    actions = r['action'][::4]
    np.testing.assert_array_equal(r['obs'][::4,34:48], np.vstack((np.zeros(14), actions[:-1])))
    targets = np.vstack((np.zeros((lag,14)), actions))[:len(actions)]
    nominal = np.asarray(read(path.parent/'reference/zero.json')['initial_qpos'][7:])
    np.testing.assert_allclose(r['target'][::4], nominal + targets, atol=1e-7, rtol=0)
    if home:
        np.testing.assert_array_equal(actions, 0)
    if policy and not home:
        for i in (0, min(CUE,n-1), n-1):
            y = policy.run(['actions'], {'obs':r['obs'][i][None]})[0][0]
            np.testing.assert_allclose(y, r['action'][i], atol=1e-6, rtol=1e-6)
    # Hash all pre-cue observations, commands, dynamics and derived measurements.
    key = (lag, seed, home)
    digest = hashlib.sha256()
    for name in sorted(r):
        digest.update(r[name][:CUE].tobytes())
    h = digest.hexdigest()
    require(prefix.setdefault(key, h) == h, f'{label}: different pre-command history')
    metrics = analyze(r, expected_target)
    for name, value in metrics.items():
        require(j[name] == value, f'{label}: saved {name} disagrees with record')
    require(n == 1000 or metrics['failure'] is not None, f'{label}: unexplained short trial')
    return j


def validate(root, weights=None):
    policy = None
    if weights is not None:
        from movement_lab.study03 import WEIGHTS, sha
        import onnxruntime as ort
        require(sha(weights) == WEIGHTS, 'Wrong expert export')
        policy = ort.InferenceSession(str(weights), providers=['CPUExecutionProvider'])
    summaries, prefix = {}, {}
    def trial(phase, label, cmd, *, target=None, seed=None, ticks=0, lag=0, home=False):
        j = check_trial(root/phase, label, cmd, seed, ticks, lag, home, target or cmd, prefix, policy)
        summaries[phase+'/'+label] = j
        return j
    for label, cmd in [('forward', (.2,0)), ('reverse', (-.2,0)), ('left',(0,.12)),
                       ('home',(0,0)), ('zero',(0,0))]:
        trial('reference', label, cmd, home=label=='home')
    for lag in (0,1):
        for label, vx in [('forward',.4),('reverse',-.3),('zero',0)]:
            trial('initiation', f'{label}-lag{lag}', (vx,0), lag=lag)
    zero = summaries['reference/zero']
    require(zero['sha256'] == summaries['initiation/zero-lag0']['sha256'], 'Zero repeat')
    for surface in ('ordinary','slick'):
        for treatment in ('push','sham'):
            j = trial('coast', f'{surface}-{treatment}', (0,0), target=(.2,0))
            require(j['condition'] == dict(push=.2 if treatment=='push' else 0.,
                                            slippery=surface=='slick'), 'Coast treatment')
    def pilot_row(label, seed, ticks, vx):
        j = trial('pilot', label, (vx,0), target=(.2 if vx else 0.,0), ticks=ticks, seed=seed)
        return dict(label=label, seed=seed, ticks=ticks, **late(j), along_m=j['along_m'],
                    com_dx_m=j['com_delta_m'][0], complete=j['complete'], steps=len(j['steps']))
    fit = [pilot_row(f'fit-{s}-{k}', s, k, .2) for s in TRAIN for k in DURATIONS]
    winner = choose(fit)
    require(read(root/'pilot/selection.json') == dict(training=fit,winner_ticks=winner),
            'Selection must use fitting data only')
    tests = []
    for seed in TEST:
        zero = pilot_row(f'test-{seed}-zero', seed, 0, 0.)
        seen = {}
        for arm, ticks, vx in [('direct',0,.2),('strong',0,.4),('fixed',30,.2),('selected',winner,.2)]:
            if (ticks,vx) not in seen:
                seen[ticks,vx] = pilot_row(f'test-{seed}-{arm}',seed,ticks,vx)
            row = seen[ticks,vx]
            passed = row['late_success'] and row['along_m'] - zero['com_dx_m'] >= .05
            tests.append(dict(arm=arm, **row, zero_label=zero['label'], success=passed))
    evaluation = read(root/'pilot/evaluation.json')
    counts = {a:sum(row['success'] for row in tests if row['arm']==a)
              for a in ('selected','fixed','direct','strong')}
    require(evaluation['tests'] == tests and evaluation['successes'] == counts, 'Held-out table')
    require(evaluation['feasible'] == (counts['selected'] >= max(3,counts['direct']+2)), 'Pilot gate')
    actual = {str(p.relative_to(root).with_suffix('')) for p in root.glob('*/*.npz')}
    require(actual == summaries.keys(), 'Unexpected or missing trajectories')
    require((root/'replay.html').read_text() == build(root), 'Replay differs from recorded frames')
    directed = {}
    for name, j in summaries.items():
        if not name.startswith(('reference/', 'initiation/')) or not np.linalg.norm(j['target_xy']):
            continue
        control = ('reference/zero' if name.startswith('reference/') else
                   'initiation/zero-lag'+str(j['condition']['lag']))
        axis = np.asarray(j['target_xy'])/np.linalg.norm(j['target_xy'])
        margin = j['along_m'] - np.dot(axis, summaries[control]['com_delta_m'])
        directed[name] = dict(control=control, margin_m=float(margin), success=bool(j['bout'] and margin>=.05))
    return dict(records=len(summaries), frames=sum(round(j['end_s']/DT) for j in summaries.values()),
                verified_prefix_groups=len(prefix), reference_comparisons=directed,
                selected_ticks=winner, held_out_successes=counts, feasible=evaluation['feasible'],
                onnx_spotcheck=policy is not None)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--resimulate', type=Path, metavar='UPSTREAM',
                   help='repeat the reference walk and first selected test in the pinned simulator')
    p.add_argument('--weights', type=Path, help='also evaluate the pinned ONNX on saved observations')
    args = p.parse_args()
    if args.resimulate and not args.weights:
        p.error('--resimulate requires --weights')
    audit = validate(args.root, args.weights)
    if args.resimulate:
        from movement_lab.study03 import load_runtime, run_trial
        runtime = load_runtime(args.resimulate, args.weights)
        selected = next(row for row in read(args.root/'pilot/evaluation.json')['tests']
                        if row['arm'] == 'selected' and row['seed'] == TEST[0])
        comparisons = ['initiation/forward-lag0', 'pilot/'+selected['label']]
        # Keep stdout machine-readable despite upstream's playback diagnostics.
        import contextlib
        import sys
        for name in comparisons:
            meta = read(args.root/(name+'.json'))
            with contextlib.redirect_stdout(sys.stderr):
                fresh, _ = run_trial(runtime, args.resimulate, args.weights,
                                     meta['command_xy'], **meta['condition'])
            with np.load(args.root/(name+'.npz')) as saved:
                require(set(saved.files) == set(fresh), 'Resimulation fields')
                for key in saved.files:
                    np.testing.assert_array_equal(saved[key], fresh[key], err_msg=f'{name}/{key}')
        audit['exact_resimulations'] = comparisons
    print(json.dumps(audit, indent=2))
