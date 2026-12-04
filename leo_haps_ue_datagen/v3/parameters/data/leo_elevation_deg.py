"""leo_elevation_deg | θ_u,s | deg
asin((p_s−p_u)·up_u / d)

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
    return elevation(g("sat_xyz")[:,:,None,:],g("ue_xyz")[:,None,:,:],g("leo_distance_m"))

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'leo_elevation_deg')
