"""bh_jitter_sigma_m | σ_s | m
sqrt(σ_disp²+(σ_θ d)²)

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
    return np.sqrt(c.fso_displacement_m**2+(c.fso_jitter_rad*g("bh_distance_m"))**2)

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'bh_jitter_sigma_m')
