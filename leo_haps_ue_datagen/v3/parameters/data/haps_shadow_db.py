"""haps_shadow_db | L_H,SF | dB
AR(1) × σ_SF,LOS/NLOS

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
    return ar1(ctx.rng("haps_shadow"),g("haps_distance_m").shape,c.shadow_rho)*np.where(g("haps_los"),c.sf_los_db,c.sf_nlos_db)

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'haps_shadow_db')
