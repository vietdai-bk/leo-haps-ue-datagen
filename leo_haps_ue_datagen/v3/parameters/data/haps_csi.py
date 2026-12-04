"""haps_csi | h_u | complex
√β[√(K/(K+1))a+z/√(K+1)]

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
    K=g("haps_rician_k")[...,None]
    return (g("haps_amplitude_gain")[...,None]*(np.sqrt(K/(1+K))*g("haps_steering")+g("haps_scatter")/np.sqrt(1+K))).astype(np.complex64)

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'haps_csi')
