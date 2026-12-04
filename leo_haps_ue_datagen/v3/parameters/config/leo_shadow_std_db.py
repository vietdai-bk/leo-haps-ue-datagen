"""leo_shadow_std_db | leo_shadow_std_db | dB / dBi
Value from selected shared config
Ku: 2.0; 2 GHz: 2.0. Proposed configuration, edit config JSON; not independently random.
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
    return c.leo_shadow_std_db

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('config', 'leo_shadow_std_db')
