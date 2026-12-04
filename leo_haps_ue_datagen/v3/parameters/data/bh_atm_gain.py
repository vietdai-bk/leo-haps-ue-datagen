"""bh_atm_gain | h_a | 1
exp(−α_st H_st/sin θ_eff)
Effective Beer–Lambert model from previous code.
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
    return np.exp(-c.fso_alpha_km*c.fso_height_km/g("bh_sin_elevation"))

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'bh_atm_gain')
