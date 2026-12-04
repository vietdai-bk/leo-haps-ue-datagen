"""leo_full_rate_bps | R̄_D | bit/s
V_D B_D log2(1+γ_D)
Full-band TDMA upper bound, not per-UE simultaneous rate.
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
    return np.where(g("leo_available"),c.leo_bw_hz*np.log2(1+g("leo_snr")),0.)

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'leo_full_rate_bps')
