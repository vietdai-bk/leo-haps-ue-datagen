"""haps_interference_w | I_u,H,com | W
sum_v≠u |h_uᴴ w_v|²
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
    return np.maximum(0,g("haps_signal_matrix_w").sum(axis=2)-g("haps_desired_w"))

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('runtime', 'haps_interference_w')
