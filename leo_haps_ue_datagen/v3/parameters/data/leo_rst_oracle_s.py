"""leo_rst_oracle_s | T_rem | s
Contiguous available-run length from t × Δt, over episode + lookahead
LEO-UE RST includes future fading: evaluation only. Lookahead: availability continues rst_lookahead_s after the episode end (same seed and satellites).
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
    full=np.concatenate([g("leo_available"),ctx.lookahead("leo_available")])
    return rst(full,c.dt_s)[0][:c.slots]

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'leo_rst_oracle_s')
