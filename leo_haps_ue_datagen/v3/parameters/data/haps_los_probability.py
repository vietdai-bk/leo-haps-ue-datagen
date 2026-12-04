"""haps_los_probability | P_LOS | 1
Interpolate LOS probability vs elevation
Prior table retained; interpolation is a modeling assumption.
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
    return np.interp(g("haps_elevation_deg"),np.arange(10,91,10),LOS[c.environment])/100

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'haps_los_probability')
