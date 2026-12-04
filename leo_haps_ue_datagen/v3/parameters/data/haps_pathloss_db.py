"""haps_pathloss_db | L_H | dB
FS+CL+SF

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
    return g("haps_fspl_db")+g("haps_clutter_db")+g("haps_shadow_db")

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'haps_pathloss_db')
