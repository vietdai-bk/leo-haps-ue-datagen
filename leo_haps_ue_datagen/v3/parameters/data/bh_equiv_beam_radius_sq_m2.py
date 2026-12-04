"""bh_equiv_beam_radius_sq_m2 | w_eq² | m²
w²√π erf(v)/(2v exp(−v²))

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
    v=g("bh_pointing_v")
    return g("bh_beam_radius_m")**2*np.sqrt(np.pi)*erf(v)/(2*v*np.exp(-v*v))

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'bh_equiv_beam_radius_sq_m2')
