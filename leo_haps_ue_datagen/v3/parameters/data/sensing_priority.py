"""sensing_priority | c_q,sen | category
c_{u_q} (always 0 = critical)
A sensing target is a critical UE: weight ω_C and Q_min,C in the QoE.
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
    return g("ue_class")[g("sensing_target_ue")]

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'sensing_priority')
