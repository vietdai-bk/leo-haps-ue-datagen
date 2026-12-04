"""haps_mu | μ | 1
(p_u−p_H)·local_axis/d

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
    axis=frame(c.lat_deg,c.lon_deg)[0]
    return np.sum((g("ue_xyz")-g("haps_xyz"))*axis,axis=-1)/g("haps_distance_m")

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'haps_mu')
