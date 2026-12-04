"""bh_pointing_v | v | 1
√π D_rx/(2√2 w)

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
    return np.sqrt(np.pi)*c.fso_aperture_m/(2*np.sqrt(2)*g("bh_beam_radius_m"))

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'bh_pointing_v')
