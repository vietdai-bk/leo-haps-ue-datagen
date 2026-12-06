"""sensing_interference_w | I_u,H,sen | W
Σ_{q: u_q≠u} P_q |h_uᴴ a_q|²/N_A
 Example values from the fixed demo heuristic. Co-channel radar waveform; target UE removes its own sensing sequence (assumption).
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
    own=g("sensing_target_ue")[None,:]==np.arange(c.ues)[:,None]
    return np.sum(g("sensing_coupling_gain")*g("sensing_alloc_w")[:,None,:]*~own[None],axis=2)

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('runtime', 'sensing_interference_w')
