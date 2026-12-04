"""leo_shadow_db | L_SF | dB
σ_SF × AR(1)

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
    return c.leo_shadow_std_db*ar1(ctx.rng("leo_shadow"),g("leo_distance_m").shape,c.shadow_rho)

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'leo_shadow_db')
