"""haps_los_latent | z_LOS | 1
Persistent uniform draw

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
    rng=ctx.rng("haps_los")
    uni=rng.uniform(size=(c.slots,c.ues))
    latent=uni.copy()
    for t in range(1,c.slots):
        latent[t]=np.where(rng.uniform(size=c.ues)<c.los_rho,latent[t-1],uni[t])
    return latent

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'haps_los_latent')
