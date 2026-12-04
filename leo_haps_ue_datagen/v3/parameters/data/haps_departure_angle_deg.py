"""haps_departure_angle_deg | ϑ_u,H | deg
asin(sqrt(μ²+ν²)) for below-HAPS targets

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
    return np.degrees(np.arcsin(np.clip(np.hypot(g("haps_mu"),g("haps_nu")),0,1)))

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'haps_departure_angle_deg')
