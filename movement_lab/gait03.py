"""Study 03 geometry, load transfer and commanded travel on 5 ms endpoints."""
import numpy as np

DT = .005
CUE = 200  # first post-command sample at 1.005 s


def steps(r):
    events = []
    found = r['found']
    for side in (0, 1):
        other = 1 - side
        # Boundaries of contiguous absent runs, including incomplete runs.
        edges = np.diff(np.r_[False, ~found[:, side], False].astype(int))
        for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            if a < CUE or a < 2 or b + 2 > len(found) or b - a < 4:
                continue
            if not (found[a-2:a, side].all() and found[b:b+2, side].all()):
                continue
            delta = r['sole'][b, side, :2] - r['sole'][a-1, side, :2]
            stance = r['sole'][a:b+1, other, :2] - r['sole'][a-1, other, :2]
            excursion = np.linalg.norm(stance, axis=1).max()
            clearance = r['clearance'][a:b, side].max()
            support = (r['load_bw'][a:b, other] >= .15).mean()
            acceptance = r['load_bw'][b:b+9, side].max()
            if (clearance >= .002 and np.linalg.norm(delta) >= .005 and
                    excursion <= .010 and support >= .8 and acceptance >= .15):
                events.append(dict(side='LR'[side], off_s=(a+1)*DT, land_s=(b+1)*DT,
                                   delta_m=delta.tolist(), clearance_m=float(clearance),
                                   stance_excursion_m=float(excursion), support_fraction=float(support),
                                   landing_peak_bw=float(acceptance)))
    return sorted(events, key=lambda event: event['land_s'])


def failure(r):
    for key in ('qpos', 'qvel', 'com', 'load_bw', 'clearance', 'sole', 'tilt_deg'):
        if not np.isfinite(r[key]).all():
            return 'nonfinite'
    if np.any(r['nonfoot']):
        return 'nonfoot'
    if np.max(r['tilt_deg']) > 45:
        return 'tilt'
    if np.min(r['qpos'][:, 2]) < .125 - .040:
        return 'height'
    return None


def alternating_steps(events, axis, start_s=0.):
    """Longest consecutive alternating sequence directed along the requested axis."""
    chain = longest = 0
    prev = None
    for ev in events:
        if ev['off_s'] < start_s:
            continue
        if np.dot(ev['delta_m'], axis) < .005:
            chain = 0
        elif prev == ev['side']:
            chain = 1
        else:
            chain += 1
        prev = ev['side']
        longest = max(chain, longest)
    return longest


def analyze(r, target):
    cause = failure(r)
    complete = len(r['time_s']) == 1000 and cause is None
    events = steps(r)
    u = np.array(target, dtype=float)
    speed = np.linalg.norm(u)
    if speed:
        u /= speed
    e0 = min(CUE-1, len(r['com'])-1)
    mid = min(599, len(r['com'])-1)
    delta = r['com'][-1, :2] - r['com'][e0, :2]
    progress = float(delta @ u)
    halves = np.diff(r['com'][[e0, mid, -1], :2] @ u)
    longest = alternating_steps(events, u)
    cross = float(delta @ [-u[1], u[0]])
    bout = bool(complete and longest >= 3 and np.all(halves > 0) and
                progress >= .060 and abs(cross) < progress)
    return dict(complete=complete, failure=cause, end_s=float(r['time_s'][-1]),
                steps=events, longest_directed_alternation=longest, bout=bout,
                com_delta_m=delta.tolist(), along_m=progress, cross_m=cross,
                half_progress_m=halves.tolist(), max_pen_m=float(r['penetration'].max()),
                slip_distance_m=(r['slip_m_s'][CUE:].sum(axis=0)*DT).tolist())
