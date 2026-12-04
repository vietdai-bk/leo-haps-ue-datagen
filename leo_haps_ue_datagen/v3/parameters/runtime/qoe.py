"""qoe | Q_u | 1
min(1,r/R_req)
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
    return np.minimum(1,g("delivered_rate_bps")/g("required_rate_bps"))

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('runtime', 'qoe')
