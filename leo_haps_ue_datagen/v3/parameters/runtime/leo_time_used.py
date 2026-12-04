"""leo_time_used | τ_D | 1
Σ_u r_u,s/R̄_u,s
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
    R=g("leo_full_rate_bps"); r=g("leo_delivered_rate_bps")
    return np.divide(r,R,out=np.zeros_like(r),where=R>0).sum(axis=2)

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('runtime', 'leo_time_used')
