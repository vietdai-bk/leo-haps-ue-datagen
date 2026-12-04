"""critical_satisfied | 1{Q≥Q_min} | bool
Critical UE and Q≥Q_min
 Not training labels; replace heuristic A/X/W with actor/SCA outputs.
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
    return g("critical_ue")[None,:]&(g("qoe")>=g("qoe_min")[None,:]-1e-9)

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('runtime', 'critical_satisfied')
