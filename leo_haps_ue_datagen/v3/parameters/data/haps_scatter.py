"""haps_scatter | z_u | complex
CN(0,I), temporal AR(1)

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
    return ar1(ctx.rng("haps_scatter"),(c.slots,c.ues,c.antennas),c.scatter_rho,True)

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'haps_scatter')
