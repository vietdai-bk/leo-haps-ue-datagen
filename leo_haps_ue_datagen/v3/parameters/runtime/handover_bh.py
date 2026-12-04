"""handover_bh | H_BH | count/cost
0.5 Σ|a(t)−a(t−1)|
 Not training labels; replace heuristic A/X/W with actor/SCA outputs.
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
    a=g("a_selection").astype(int)
    return np.r_[0.,.5*np.abs(np.diff(a,axis=0)).sum(axis=1)]

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('runtime', 'handover_bh')
