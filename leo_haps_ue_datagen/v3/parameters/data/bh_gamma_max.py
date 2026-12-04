"""bh_gamma_max | γ_max | 1
(ℛ P_t h_a A_0/σ_n)²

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
    return (c.fso_responsivity*g("bh_tx_power_w")*g("bh_atm_gain")*g("bh_pointing_A")/c.fso_noise_a)**2

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'bh_gamma_max')
