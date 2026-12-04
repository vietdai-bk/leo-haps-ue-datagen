"""leo_pathloss_db | L_D | dB
FS+CL+SF+GAS+RAIN+CLD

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
    return g("leo_fspl_db")+g("leo_clutter_db")+g("leo_shadow_db")+g("leo_gas_db")+g("leo_rain_db")+g("leo_cloud_db")

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'leo_pathloss_db')
