"""cloud_coeff_db_m2_kg | cloud_coeff_db_m2_kg | dB m²/kg
Value from selected shared config
Ku: 0.08; 2 GHz: 0.0. Proposed configuration, edit config JSON; not independently random.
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
    return c.cloud_coeff_db_m2_kg

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('config', 'cloud_coeff_db_m2_kg')
