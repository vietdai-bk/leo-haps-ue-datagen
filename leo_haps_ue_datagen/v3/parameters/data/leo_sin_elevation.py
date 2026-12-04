"""leo_sin_elevation | sin θ_eff | 1
max(sin θ,sin 10°)
Clamped for invalid/below-horizon links; mask excludes them.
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
    return np.maximum(np.sin(np.radians(g("leo_elevation_deg"))),np.sin(np.radians(10)))

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'leo_sin_elevation')
