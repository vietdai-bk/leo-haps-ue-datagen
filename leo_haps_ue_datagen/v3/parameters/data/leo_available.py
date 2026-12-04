"""leo_available | V_D | bool
θ≥θ_min and γ≥γ_min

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
    return (g("leo_elevation_deg")>=c.min_leo_elev_deg)&(g("leo_snr")>=10**(c.min_leo_snr_db/10))

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'leo_available')
