"""leo_rx_power_w | P_rx,D | W
P_tx G_tx G_rx g_D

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
    return c.leo_power_w*g("leo_tx_gain_linear")*g("leo_rx_gain_linear")*g("leo_gain")

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'leo_rx_power_w')
