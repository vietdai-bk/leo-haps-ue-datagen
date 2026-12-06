"""sensing_snr_per_w | γ̃_q | 1/W
G_echo N_p T_p / N_0,sen
Nominal radar SNR per watt (γ_q = P_q γ̃_q); ignores clutter/self-interference.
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
    return g("sensing_echo_gain")*g("sensing_integration_s")/g("sensing_noise_density")

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'sensing_snr_per_w')
