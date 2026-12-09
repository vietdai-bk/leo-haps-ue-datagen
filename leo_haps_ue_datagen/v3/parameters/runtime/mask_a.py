"""[no LEO available,V_BH] (C2: exactly one LEO when any is available)."""
if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
import numpy as np
from leo_haps_ue_datagen.v3.dataset_loader import mask_a,mask_x,ue_order
def compute(ctx):
    c=ctx.c
    return np.stack([mask_a(ctx._episode.slot(t)) for t in range(c.slots)])
if __name__=='__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('runtime','mask_a')
