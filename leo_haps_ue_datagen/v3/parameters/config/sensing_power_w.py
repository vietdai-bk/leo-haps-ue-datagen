"""sensing_power_w | P_H,sen,max | W
Value from selected shared config
Ku: 8.0; 2 GHz: 8.0. Proposed configuration, edit config JSON; not independently random. Cap on the total sensing power over the K targets (datagen_sband: 7.0).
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
    return c.sensing_power_w

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('config', 'sensing_power_w')
