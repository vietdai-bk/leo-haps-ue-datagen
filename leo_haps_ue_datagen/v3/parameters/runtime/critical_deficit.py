"""critical_deficit | D_C | 1
Σ_{u∈U_C} δ_u + Σ_q max(0,Q_min,C−Q_q,sen)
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
    return np.sum(g("qoe_deficit")[:,g("critical_ue")],axis=1)+np.maximum(0,c.qmin_c-g("sensing_qoe")).sum(axis=1)

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('runtime', 'critical_deficit')
