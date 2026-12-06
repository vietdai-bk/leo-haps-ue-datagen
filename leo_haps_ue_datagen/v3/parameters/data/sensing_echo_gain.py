"""sensing_echo_gain | G_echo,q | 1
G_tx G_rx λ_H² σ_RCS/[(4π)³d⁴ℒ]
Echo power per watt of sensing power (P_echo = P_sen G_echo).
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
    return g("sensing_tx_gain_linear")*g("sensing_rx_gain_linear")*g("haps_wavelength_m")**2*c.sensing_rcs_m2/((4*np.pi)**3*g("sensing_distance_m")**4*g("sensing_loss_factor"))

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'sensing_echo_gain')
