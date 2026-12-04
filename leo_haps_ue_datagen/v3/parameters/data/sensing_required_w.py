"""sensing_required_w | P_sen,min | W
P_sen Γ/γ_sen
Required power under nominal model, not optimized power.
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
    return g("sensing_reserved_w")*g("sensing_min_snr")/g("sensing_snr")

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'sensing_required_w')
