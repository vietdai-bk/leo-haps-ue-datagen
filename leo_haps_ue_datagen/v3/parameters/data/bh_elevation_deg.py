"""bh_elevation_deg | θ_s,H | deg
asin((p_tx−p_rx)·up_rx/d)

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
    return elevation(g("sat_xyz"),g("haps_xyz"),g("bh_distance_m"))

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'bh_elevation_deg')
