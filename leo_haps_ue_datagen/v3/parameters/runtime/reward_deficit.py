"""reward_deficit | D_net/W | 1
D_net/(Σ_u ω_u + K ω_C)
 Example values from the fixed demo heuristic. In [0, 1].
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
    return g("network_deficit")/(g("priority_weight").sum()+c.sensing_targets*c.weight_c)

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('runtime', 'reward_deficit')
