"""fiveqi_c | 5QI_C | category
Value from selected shared config
Ku: 67; 2 GHz: 67. Proposed configuration, edit config JSON; not independently random. 3GPP TS 23.501 Table 5.7.4-1: mission critical video (GBR).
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
    return c.fiveqi_c

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('config', 'fiveqi_c')
