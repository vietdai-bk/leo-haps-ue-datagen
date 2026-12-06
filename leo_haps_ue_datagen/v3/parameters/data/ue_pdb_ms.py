"""ue_pdb_ms | PDB_u | ms
Packet delay budget of 5QI_u
Metadata from the 5QI table; latency is not simulated.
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
    return np.array([FIVEQI[int(q)][2] for q in g("ue_5qi")],dtype=float)

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'ue_pdb_ms')
