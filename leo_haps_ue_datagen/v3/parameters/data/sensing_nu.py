"""sensing_nu | ν_q | 1
(p_q−p_H)·n/d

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
    return np.sum((g("sensing_xyz")-g("haps_xyz"))*frame(c.lat_deg,c.lon_deg)[1],axis=-1)/g("sensing_distance_m")

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'sensing_nu')
