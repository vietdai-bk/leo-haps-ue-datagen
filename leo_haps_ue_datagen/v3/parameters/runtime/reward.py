"""reward | r_t | 1
Q/W−λ_D D/W−λ_C D_C/(N_C+K)−λ_BH H_BH−λ_UE H_UE/U
 Example values from the fixed demo heuristic. Same formula as dataset_loader.slot_reward (DRL environment).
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
    return (g("reward_qoe")-c.lambda_deficit*g("reward_deficit")-c.lambda_critical*g("reward_critical")
            -c.lambda_bh_ho*g("handover_bh")-c.lambda_ue_ho*g("handover_ue")/c.ues)

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('runtime', 'reward')
