"""leo_fspl_db | L_FS | dB
20log10(4πd/λ_D)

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
    return 20*np.log10(4*np.pi*g("leo_distance_m")/g("leo_wavelength_m"))

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'leo_fspl_db')
