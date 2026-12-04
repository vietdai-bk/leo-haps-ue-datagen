"""bh_capacity_bps | C_s,BH | bit/s
V_BH C_BH,raw
Backhaul data rate upper bound; selected capacity is runtime dependent.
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
    return np.where(g("bh_available"),g("bh_capacity_raw_bps"),0.)

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'bh_capacity_bps')
