"""haps_comm_power_w | P_H,com | W
P_H,max−Σ_q P_q,sen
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
    return c.haps_power_w-g("sensing_alloc_w").sum(axis=1)

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('runtime', 'haps_comm_power_w')
