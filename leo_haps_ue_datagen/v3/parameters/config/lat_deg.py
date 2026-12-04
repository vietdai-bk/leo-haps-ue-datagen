"""lat_deg | lat_deg | deg
Value from selected shared config
Ku: 35.6762; 2 GHz: 35.6762. Proposed configuration, edit config JSON; not independently random.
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
    return c.lat_deg

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('config', 'lat_deg')
