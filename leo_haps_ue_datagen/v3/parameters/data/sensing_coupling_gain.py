"""sensing_coupling_gain | |h_uᴴ a_q|²/N_A | 1
|h_uᴴ a_q|²/N_A
Power received by UE u per watt of sensing beam q (I_u,sen = Σ_q P_q × this).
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
    return (np.abs(np.einsum("tun,tkn->tuk",g("haps_csi").conj(),g("sensing_steering")))**2/g("antenna_count")).astype(np.float32)

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'sensing_coupling_gain')
