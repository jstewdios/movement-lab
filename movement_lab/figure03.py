"""Plot the first held-out pair and its contact sequence from saved physics."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def figure(root, output):
    rows = json.loads((root/'pilot/evaluation.json').read_text())['tests']
    first = {r['arm']: r for r in rows if r['seed'] == 311}
    fig, (travel, loads) = plt.subplots(2, 1, figsize=(8.4, 5.2), sharex=True,
                                        constrained_layout=True)
    colors = dict(selected='#006b61', direct='#5a6573', fixed='#876da1')
    for arm, name in [('fixed','Fixed 0.60 s pulse'),('selected','Selected pulse'),('direct','Direct request')]:
        with np.load(root/'pilot'/(first[arm]['label']+'.npz')) as r:
            t = r['time_s']
            travel.plot(t, (r['com'][:,0]-r['com'][199,0])*1000, label=name,
                        color=colors[arm], lw=2)
            if arm == 'selected':
                for i, (foot, color) in enumerate([('Left','#007665'),('Right','#71569c')]):
                    loads.plot(t, r['load_bw'][:,i], color=color, label=foot, lw=.95)
    duration = first['selected']['ticks']*.02
    for ax in (travel, loads):
        ax.axvspan(1.,1.+duration,color='#efc477',alpha=.4,zorder=-2)
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.23)
        ax.legend(frameon=False,loc='upper left',ncol=3)
    travel.set(title='The same slow command sustains two different motions',
               ylabel='Forward COM travel (mm)')
    loads.set(title='Alternating sole loads after the selected startup pulse',
              xlabel='Simulation time (s)', ylabel='Normal load / body weight', xlim=(0,5))
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    figure(args.root, args.output)
