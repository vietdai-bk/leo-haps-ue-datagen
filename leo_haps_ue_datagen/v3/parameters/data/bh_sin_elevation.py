"""bh_sin_elevation | sin θ_eff | 1
max(sin θ,1e−6)
Below-horizon values excluded by mask.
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
    return np.maximum(np.sin(np.radians(g("bh_elevation_deg"))),1e-6)

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'bh_sin_elevation')
