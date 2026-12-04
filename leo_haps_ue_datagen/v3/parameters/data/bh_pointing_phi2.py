"""bh_pointing_phi2 | φ² | 1
w_eq²/(4σ_s²)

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
    return g("bh_equiv_beam_radius_sq_m2")/(4*g("bh_jitter_sigma_m")**2)

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'bh_pointing_phi2')
