"""fiveqi_n | 5QI_N | category
Value from selected shared config
Ku: 9; 2 GHz: 9. Proposed configuration, edit config JSON; not independently random. 3GPP TS 23.501 Table 5.7.4-1: best effort (buffered video, www).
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
    return c.fiveqi_n

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('config', 'fiveqi_n')
