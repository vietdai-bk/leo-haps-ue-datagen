"""sensing_target_ue | u_q | index
K critical UEs with the highest mean speed in the episode
Sensing targets are critical UEs (e.g. rescue vehicles); fixed for the episode.
"""
if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
import numpy as np
from leo_haps_ue_datagen.v3.model_helpers import *

def compute(ctx):
    c = ctx.c
    g = ctx.get
    en=g("ue_en")
    speed=np.linalg.norm(np.diff(en,axis=0),axis=-1).mean(axis=0) if en.shape[0]>1 else np.zeros(en.shape[1])
    crit=np.flatnonzero(g("ue_class")==0)
    return np.sort(crit[np.argsort(-speed[crit],kind="stable")][:c.sensing_targets]).astype(np.int64)

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'sensing_target_ue')
