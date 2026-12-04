"""bh_available | V_BH | bool
θ≥θ_BH,min and C_raw≥C_min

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
    return (g("bh_elevation_deg")>=c.min_bh_elev_deg)&(g("bh_capacity_raw_bps")>=c.fso_min_bps)

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'bh_available')
