"""bh_mean_snr | E[γ] | 1
γ_max φ²/(φ²+2)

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
    phi=g("bh_pointing_phi2")
    return g("bh_gamma_max")*phi/(phi+2)

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'bh_mean_snr')
