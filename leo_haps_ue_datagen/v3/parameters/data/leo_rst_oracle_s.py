"""leo_rst_oracle_s | T_rem | s
Backward contiguous available-run length × Δt
BH model forecast with known orbit; LEO-UE RST evaluation only (future fading).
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
    return rst(g("leo_available"),c.dt_s)[0]

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'leo_rst_oracle_s')
