"""leo_cloud_db | L_CLD | dB
K_L M/sin θ_eff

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
    return c.cloud_coeff_db_m2_kg*g("cloud_kg_m2")[:,None,:]/g("leo_sin_elevation")

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'leo_cloud_db')
