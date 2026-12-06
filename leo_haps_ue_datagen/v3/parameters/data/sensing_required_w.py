"""sensing_required_w | P_q,sen,min | W
Γ/γ̃_q
Minimum sensing power for target q to reach Γ.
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
    return g("sensing_min_snr")[:,None]/g("sensing_snr_per_w")

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'sensing_required_w')
