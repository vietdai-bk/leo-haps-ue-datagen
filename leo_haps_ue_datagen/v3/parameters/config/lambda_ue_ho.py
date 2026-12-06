"""lambda_ue_ho | λ_UE | 1
Value from selected shared config
Ku: 0.1; 2 GHz: 0.1. Proposed configuration, edit config JSON; not independently random. Reward cost when every UE changes its serving node (per fraction of UEs).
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
    return c.lambda_ue_ho

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('config', 'lambda_ue_ho')
