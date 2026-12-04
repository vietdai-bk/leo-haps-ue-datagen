"""sensing_elevation_deg | θ_q,H | deg
Elevation at target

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
    return np.full(c.slots,elevation(g("haps_xyz"),g("sensing_xyz"),g("sensing_distance_m")[0]))

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'sensing_elevation_deg')
