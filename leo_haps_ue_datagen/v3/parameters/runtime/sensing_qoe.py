"""sensing_qoe | Q_q,sen | 1
min(1,γ_q,sen/Γ)
 Example values from the fixed demo heuristic.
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
    return np.minimum(1,g("sensing_snr")/g("sensing_min_snr")[:,None])

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('runtime', 'sensing_qoe')
