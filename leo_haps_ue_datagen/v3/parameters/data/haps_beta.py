"""haps_beta | β_u,H | 1
10^((G_H,peak+G_UE−L_H)/10)/N_A
Peak gain convention; no double array gain.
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
    return 10**((c.haps_peak_gain_db+c.haps_ue_rx_gain_db-g("haps_pathloss_db"))/10)/g("antenna_count")

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'haps_beta')
