"""cloud_kg_m2 | M_u | kg/m²
Scenario cloud × (1+0.1z), clipped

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
    return np.maximum(0,{"clear":.05,"rain":.5,"storm":1.}[ctx.scenario]*(1+.1*g("weather_latent")))

if __name__ == '__main__':
    from leo_haps_ue_datagen.v3.parameter_cli import main
    main('data', 'cloud_kg_m2')
