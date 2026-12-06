"""rst_lookahead_s | T_look | s
Value from selected shared config
Ku: 240.0; 2 GHz: 240.0. Proposed configuration, edit config JSON; not independently random. ≥ longest pass above 30 deg (~215 s TLE, ~228 s synthetic).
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
    return c.rst_lookahead_s

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('config', 'rst_lookahead_s')
