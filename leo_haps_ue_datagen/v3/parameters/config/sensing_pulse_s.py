"""sensing_pulse_s | T_p | s
Value from selected shared config
Ku: 1e-05; 2 GHz: 1e-05. Proposed configuration, edit config JSON; not independently random.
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
    return c.sensing_pulse_s

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('config', 'sensing_pulse_s')
