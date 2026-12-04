"""bh_capacity_raw_bps | C_BH,raw | bit/s
B_FSO ∫₀¹ log2(1+γ_max z^(2/φ²)) dz
Gauss–Legendre 256 points.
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
    return fso_integral(g("bh_gamma_max"),g("bh_pointing_phi2"),c.fso_bw_hz)

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'bh_capacity_raw_bps')
