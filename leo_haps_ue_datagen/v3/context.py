"""One dependency graph and one seeded context per episode.
Each parameter module is evaluated once. Random streams are stable under changes
in evaluation order, and shared coupled processes (orbit/mobility) are cached.
"""
import hashlib,importlib,json
from pathlib import Path
import numpy as np
from leo_haps_ue_datagen.v3 import orbit as orbit_model,ue_mobility
from leo_haps_ue_datagen.v3.dataset_loader import Episode,smoke_action,allocate
REGISTRY=json.loads(Path(__file__).with_name('parameter_registry.json').read_text(encoding='utf-8'))
BY_NAME={r['name']:r for r in REGISTRY}
assert len(BY_NAME)==len(REGISTRY)
class Context:
    def __init__(self,c,seed=42,scenario='clear',tle=None,start=None):
        self.c=c.validate(); self.seed=int(seed); self.scenario=scenario; self.tle=tle; self.start=start
        if self.seed<0: raise ValueError('seed must be nonnegative')
        if scenario not in ('clear','rain','storm'): raise ValueError('Invalid scenario')
        if tle and not start: raise ValueError('TLE requires start UTC')
        self.cache={}; self._orbit=None; self._mobility=None; self._actions={}; self._results={}; self.active=set()
        self._episode=Episode.__new__(Episode); self._episode.c=self.c; self._episode.arr=self
    def rng(self,key):
        # Not Python hash(): stable across platforms and process restarts.
        words=np.frombuffer(hashlib.sha256(key.encode()).digest()[:16],dtype='<u4').tolist()
        return np.random.default_rng(np.random.SeedSequence([self.seed,*words]))
    def orbit(self):
        if self._orbit is None: self._orbit=orbit_model.tle(self.c,self.tle,self.start) if self.tle else orbit_model.synthetic(self.c,self.rng('orbit'))
        return self._orbit
    def mobility(self):
        if self._mobility is None:self._mobility=ue_mobility.generate(self.c,self.rng('mobility'))
        return self._mobility
    def get(self,name):
        if name in self.cache: return self.cache[name]
        if name in self.active: raise RuntimeError('Dependency cycle: '+name)
        row=BY_NAME[name];self.active.add(name)
        try:
            mod=importlib.import_module(f'leo_haps_ue_datagen.v3.parameters.{row["kind"]}.{name}')
            v=np.asarray(mod.compute(self))
            if v.dtype.kind not in 'US' and not np.isfinite(v).all():raise ValueError('Nonfinite '+name)
            expected=tuple({'T':self.c.slots,'U':self.c.ues,'S':self.c.satellites,'S+1':self.c.satellites+1,'N_A':self.c.antennas}.get(x,int(x) if x.isdigit() else None) for x in row['shape'].split(',')) if row['shape']!='scalar' else ()
            if v.shape!=expected:raise ValueError(f'{name}: got {v.shape}; expected {expected}')
            self.cache[name]=v;return v
        finally:self.active.remove(name)
    __getitem__=get
    def demo_action(self,t):
        if t not in self._actions:self._actions[t]=smoke_action(self._episode.slot(t))
        return self._actions[t]
    def demo_result(self,t):
        if t not in self._results:self._results[t]=allocate(self._episode.slot(t),*self.demo_action(t))
        return self._results[t]
