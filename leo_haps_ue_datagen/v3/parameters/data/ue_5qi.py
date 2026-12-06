"""ue_5qi | 5QI_u | category
Class lookup (critical, important, normal)
3GPP TS 23.501 Table 5.7.4-1.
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
    return np.array([c.fiveqi_c,c.fiveqi_i,c.fiveqi_n],dtype=np.int64)[g("ue_class")]

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'ue_5qi')
