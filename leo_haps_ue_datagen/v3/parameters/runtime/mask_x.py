"""Association mask for the heuristic prefix (outage/HAPS/selected LEO): connectivity and remaining backhaul / LEO time; outage only if unreachable."""
if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
import numpy as np
from leo_haps_ue_datagen.v3.dataset_loader import mask_a,mask_x,ue_order
def compute(ctx):
    c=ctx.c
    out=np.empty((c.slots,c.ues,3),dtype=bool)
    for t in range(c.slots):
        o=ctx._episode.slot(t); a,x,*_=ctx.demo_action(t); prefix=[]
        for u in ue_order(o):
            out[t,u]=mask_x(o,a,prefix,u); prefix.append(x[u])
    return out
if __name__=='__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('runtime','mask_x')
