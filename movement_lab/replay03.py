"""Build a portable paired replay from measurements; no dynamics or assets."""
import argparse
import json
from pathlib import Path
import numpy as np


def build(root):
    selection = json.loads((root/'pilot/evaluation.json').read_text())
    first = {row['arm']: row['label'] for row in selection['tests'] if row['seed'] == 311}
    entries = [('initiation/forward-lag0', 'Forward · 0.40 m/s'),
               ('reference/forward', 'Forward · 0.20 m/s'),
               ('pilot/'+first['selected'], 'Selected pulse · seed 311'),
               ('pilot/'+first['direct'], 'Direct request · seed 311'),
               ('pilot/'+first['fixed'], 'Fixed pulse · seed 311'),
               ('reference/zero', 'Zero command'),
               ('reference/reverse', 'Reverse · −0.20 m/s'),
               ('reference/left', 'Left · +0.12 m/s'),
               ('reference/home', 'Powered HOME hold'),
               ('coast/slick-push', 'Low friction · external push'),
               ('coast/slick-sham', 'Low friction · sham'),
               ('initiation/forward-lag1', 'Forward · 20 ms delay')]
    trials = []
    for path, label in entries:
        meta = json.loads((root/(path+'.json')).read_text())
        with np.load(root/(path+'.npz')) as r:
            # Preserve final frame, including a failure between policy ticks.
            idx = np.unique(np.r_[np.arange(3, len(r['time_s']), 4), len(r['time_s'])-1])
            mm = lambda key: (r[key][idx]*1000).round(1).tolist()
            trials.append(dict(label=label, path=path, t=r['time_s'][idx].round(3).tolist(),
                               links=mm('xpos'), sole=mm('sole'), com=mm('com'),
                               cue_com=(r['com'][199]*1000).tolist(), parent=meta['body_parent'],
                               foot=meta['foot_body'], load=r['load_bw'][idx].round(2).tolist(),
                               twist=r['obs'][idx,48:50].round(3).tolist(),
                               contact=(r['found'] @ [1,2]).tolist(),
                               lands=[e['land_s'] for e in meta['steps']],
                               failure=meta['failure'], end=meta['end_s']))
    template = Path(__file__).with_name('replay03.html').read_text()
    return template.replace('/* RECORDS */', json.dumps(trials, separators=(',',':')))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(build(args.root))
