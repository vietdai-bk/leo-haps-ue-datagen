"""network_deficit | D_net | 1
Σ_u ω_u δ_u + ω_C Σ_q max(0,Q_min,C−Q_q,sen)
 Example values from the fixed demo heuristic.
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
    return g("qoe_deficit")@g("priority_weight")+c.weight_c*np.maximum(0,c.qmin_c-g("sensing_qoe")).sum(axis=1)

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('runtime', 'network_deficit')
