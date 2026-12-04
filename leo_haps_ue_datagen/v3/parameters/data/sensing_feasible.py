"""sensing_feasible | V_sen | bool
γ_sen≥Γ and θ≥θ_min
Outage retained.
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
    return (g("sensing_snr")>=g("sensing_min_snr"))&(g("sensing_elevation_deg")>=c.min_haps_elev_deg)

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'sensing_feasible')
