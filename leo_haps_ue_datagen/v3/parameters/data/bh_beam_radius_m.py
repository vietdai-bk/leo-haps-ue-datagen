"""bh_beam_radius_m | w(d) | m
w_0 sqrt(1+(2d/(k w_0²))²)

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
    w=g("bh_waist_m")
    return w*np.sqrt(1+(2*g("bh_distance_m")/(g("bh_wave_number")*w*w))**2)

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'bh_beam_radius_m')
