"""leo_distance_m | d_u,s | m
||p_s−p_u||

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
    return np.linalg.norm(g("sat_xyz")[:,:,None,:]-g("ue_xyz")[:,None,:,:],axis=-1)

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'leo_distance_m')
