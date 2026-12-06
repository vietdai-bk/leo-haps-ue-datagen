"""sensing_beam | w̄_q,H,sen | sqrt(W)
sqrt(P_q/N_A) a_q
 Example values from the fixed demo heuristic.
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
    return (np.sqrt(g("sensing_alloc_w")/g("antenna_count"))[...,None]*g("sensing_steering")).astype(np.complex64)

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('runtime', 'sensing_beam')
