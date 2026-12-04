"""Select the duration of an initiating command, then freeze it for test."""
import time

import numpy as np

from movement_lab.study03 import record, write_json

TRAIN = (301, 302)
TEST = (311, 312, 313, 314)
DURATIONS = (0, 10, 20, 40, 50)


def late(row):
    run = longest = 0
    previous = None
    for step in row['steps']:
        if step['off_s'] < 3:
            continue
        directed = step['delta_m'][0] >= .005
        run = (run + 1 if previous != step['side'] else 1) if directed else 0
        longest = max(longest, run)
        previous = step['side']
    dx = row['half_progress_m'][1]
    ok = row['bout'] and longest >= 3 and dx >= .08
    return dict(late_forward_m=dx, late_alternation=longest, late_success=ok,
                speed_error=abs(dx / 2 - .2) if row['complete'] else 1.)


def choose(rows):
    def rank(ticks):
        data = [r for r in rows if r['ticks'] == ticks]
        return (-sum(r['late_success'] for r in data), np.mean([r['speed_error'] for r in data]), ticks)
    return min(DURATIONS, key=rank)


def pilot(args, runtime):
    start = time.monotonic()
    def trial(label, seed, ticks, vx):
        if time.monotonic() - start > 180:
            raise TimeoutError('Pilot launch budget reached; completed records retained')
        target = (.2, 0.) if vx else (0., 0.)
        row = record(args.out, label, runtime, args, target, (vx, 0.), seed=seed, pulse_ticks=ticks)
        return dict(label=label, seed=seed, ticks=ticks, **late(row), along_m=row['along_m'],
                    com_dx_m=row['com_delta_m'][0], complete=row['complete'], steps=len(row['steps']))
    fit = [trial(f'fit-{seed}-{ticks}', seed, ticks, .2) for seed in TRAIN for ticks in DURATIONS]
    winner = choose(fit)
    write_json(args.out / 'selection.json', dict(training=fit, winner_ticks=winner))
    tests = []
    for seed in TEST:
        zero = trial(f'test-{seed}-zero', seed, 0, 0.)
        rows = {}
        for name, ticks, vx in [('direct', 0, .2), ('strong', 0, .4), ('fixed', 30, .2),
                               ('selected', winner, .2)]:
            if (ticks, vx) not in rows:
                rows[ticks, vx] = trial(f'test-{seed}-{name}', seed, ticks, vx)
            row = rows[ticks, vx]
            ok = row['late_success'] and row['along_m'] - zero['com_dx_m'] >= .05
            tests.append(dict(arm=name, **row, zero_label=zero['label'], success=ok))
    count = {name: sum(r['success'] for r in tests if r['arm'] == name)
             for name in ('direct','strong','fixed','selected')}
    write_json(args.out / 'evaluation.json', dict(tests=tests, successes=count, wall_s=time.monotonic()-start,
               feasible=count['selected'] >= 3 and count['selected'] >= count['direct']+2))
