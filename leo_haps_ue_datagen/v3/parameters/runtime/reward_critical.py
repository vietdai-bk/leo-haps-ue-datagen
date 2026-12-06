"""reward_critical | D_C/(N_C+K) | 1
D_C/(N_C+K)
 Example values from the fixed demo heuristic. Mean critical shortfall (C1 and sensing), in [0, 1].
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
    return g("critical_deficit")/(g("critical_ue").sum()+c.sensing_targets)

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('runtime', 'reward_critical')
