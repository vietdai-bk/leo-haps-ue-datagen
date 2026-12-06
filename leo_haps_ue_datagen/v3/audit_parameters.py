"""Audit the per-parameter modules against parameter_registry.json.

Static checks (no data generated):
  1. registry rows <-> parameters/<kind>/<name>.py are one-to-one; every module has compute().
  2. Each module's real dependencies (g("x") calls and c.<field> reads) equal the
     dependencies declared in the registry (parameter names and config.<field> tokens).
  3. Every Config field is exported by exactly one config parameter returning c.<field>.
  4. The parameter dependency graph is acyclic.
Dynamic checks (small synthetic episode, --dynamic):
  5. Every parameter evaluates with the registry shape (Context.get enforces it).
  6. Perturbing one config field changes ONLY parameters downstream of that field
     in the declared graph (detects hidden links), and changes at least one of them.
  7. A single-parameter run equals the same parameter in a full context (bitwise).
"""
import argparse, ast, json, re, sys
from dataclasses import fields, replace
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
REG = json.loads((ROOT / 'parameter_registry.json').read_text(encoding='utf-8'))
NAMES = {r['name'] for r in REG}
# Array dimensions define shapes/loops everywhere; they are implicit dependencies.
DIMS = {'slots', 'ues', 'satellites', 'nx', 'ny', 'antennas', 'sensing_targets'}
# Demo runtime modules evaluate the loader's full per-slot state (Episode.slot + heuristic).
OPAQUE = {'ctx.demo_action', 'ctx.demo_result', 'ctx._episode'}
# Helpers that receive the whole Config and read fields internally (geometry.py / model_helpers.py).
HELPER_READS = {'haps': {'lat_deg', 'lon_deg', 'haps_alt_m'}, 'ground': {'lat_deg', 'lon_deg'}, 'upa': {'nx', 'ny'}}
# Shared generators read Config directly; their reads are attributed to the parameters that call them.
SHARED = {'ctx.orbit': ['sat_xyz', 'sat_id'], 'ctx.mobility': ['ue_class', 'ue_en', 'required_rate_bps'],
          'ctx.demo_action': [], 'ctx.demo_result': [], 'ctx._episode': [],
          'ctx.lookahead': ['bh_rst_oracle_s', 'bh_rst_censored', 'leo_rst_oracle_s', 'leo_rst_censored']}


def code_deps(path):
    tree = ast.parse(path.read_text(encoding='utf-8'))
    fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'compute'), None)
    if fn is None:
        return None, None, None
    params, cfg, shared = set(), set(), set()
    for n in ast.walk(fn):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == 'g' and n.args \
                and isinstance(n.args[0], ast.Constant):
            params.add(n.args[0].value)
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == 'c':
            cfg.add(n.attr)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in HELPER_READS \
                and any(isinstance(x, ast.Name) and x.id == 'c' for x in n.args):
            cfg |= HELPER_READS[n.func.id]
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == 'ctx':
            shared.add('ctx.' + n.attr)
    return params, cfg, shared


def declared(row):
    text = row['dependencies']
    cfg = set(re.findall(r'config\.(\w+)', text))
    text = re.sub(r"config\.\w+|rng stream '\w+'", ' ', text)
    params = {t for t in re.findall(r'\b[A-Za-z_][A-Za-z0-9_]*\b', text) if t in NAMES}
    return params, cfg


def static_audit():
    from leo_haps_ue_datagen.v3.config import Config
    errors, warnings = [], []
    files = {p.relative_to(ROOT).as_posix() for p in (ROOT / 'parameters').rglob('*.py') if p.name != '__init__.py'}
    reg_files = {r['python_file'] for r in REG}
    for f in sorted(files - reg_files): errors.append(f'module without registry row: {f}')
    for f in sorted(reg_files - files): errors.append(f'registry row without module: {f}')
    graph, cfg_reads = {}, {}
    cfg_fields = {f.name for f in fields(Config)}
    for r in REG:
        n, path = r['name'], ROOT / r['python_file']
        if not path.exists(): continue
        if r['python_file'] != f"parameters/{r['kind']}/{n}.py": errors.append(f'{n}: path does not match kind/name')
        p, c, sh = code_deps(path)
        if p is None: errors.append(f'{n}: no compute()'); continue
        for bad in sorted(p - NAMES): errors.append(f'{n}: g("{bad}") is not a registered parameter')
        for bad in sorted(c - cfg_fields - {'antennas'}): errors.append(f'{n}: c.{bad} is not a Config field')
        dp, dc = declared(r)
        if sh & OPAQUE:
            graph[n] = p | {x['name'] for x in REG if x['kind'] == 'data'}; cfg_reads[n] = set(cfg_fields)
            continue
        if r['kind'] != 'config':
            if p != dp:
                if p - dp: errors.append(f'{n}: used but not declared: {sorted(p - dp)}')
                if dp - p: warnings.append(f'{n}: declared but not used in compute(): {sorted(dp - p)}')
            # Shared processes read Config internally; their declared config tokens are documentation.
            if not (sh & {'ctx.orbit', 'ctx.mobility'}) and c - dc - DIMS:
                errors.append(f'{n}: config read but not declared: {sorted(c - dc - DIMS)}')
        graph[n] = p; cfg_reads[n] = c | dc
    config_rows = [r for r in REG if r['kind'] == 'config']
    exported = {}
    for r in config_rows:
        p, c, _ = code_deps(ROOT / r['python_file'])
        if c and len(c) == 1: exported.setdefault(next(iter(c)), []).append(r['name'])
    for f in sorted(cfg_fields):
        if len(exported.get(f, [])) != 1: errors.append(f'Config.{f} exported by {exported.get(f, [])} (expected exactly one)')
    # cycle detection
    state = {}
    def visit(n, stack):
        if state.get(n) == 1: errors.append('cycle: ' + ' -> '.join(stack + [n])); return
        if state.get(n) == 2: return
        state[n] = 1
        for d in graph.get(n, ()): visit(d, stack + [n])
        state[n] = 2
    for n in graph: visit(n, [])
    return errors, warnings, graph, cfg_reads


def downstream(field, graph, cfg_reads):
    hit = {n for n, c in cfg_reads.items() if field in c}
    changed = True
    while changed:
        changed = False
        for n, deps in graph.items():
            if n not in hit and deps & hit: hit.add(n); changed = True
    return hit


def bump(v):
    if isinstance(v, bool): return v
    if isinstance(v, int): return v + 1
    if isinstance(v, float): return v * 1.03 + 1e-3
    return v


def dynamic_audit(graph, cfg_reads, seed=7):
    from leo_haps_ue_datagen.v3.config import profile
    from leo_haps_ue_datagen.v3.context import Context
    errors = []
    base = replace(profile('research_ku'), slots=12, ues=4, satellites=3, nx=4, ny=4, max_streams=4)
    def evaluate(c):
        ctx = Context(c, seed, 'rain')
        return {r['name']: ctx.get(r['name']) for r in REG}
    ref = evaluate(base)
    # Dimension fields change shapes everywhere; orbit/mobility have their own constraints.
    skip = {'slots', 'ues', 'satellites', 'nx', 'ny', 'dt_s', 'profile', 'environment', 'max_streams',
            'sensing_targets'}
    for f in fields(base):
        if f.name in skip: continue
        v = getattr(base, f.name); nv = bump(v)
        if f.name in ('critical_fraction', 'important_fraction'): nv = v * 0.5
        if f.name.endswith('_rho') or f.name in ('qmin_c', 'qmin_i', 'qmin_n'): nv = v * 0.9
        try:
            c2 = replace(base, **{f.name: nv}).validate()
        except ValueError:
            continue
        out = evaluate(c2)
        diff = {n for n in ref if ref[n].shape != out[n].shape or not np.array_equal(ref[n], out[n])}
        allowed = downstream(f.name, graph, cfg_reads)
        hidden = diff - allowed
        if hidden: errors.append(f'Config.{f.name}: changed undeclared parameters {sorted(hidden)}')
        if not diff: errors.append(f'Config.{f.name}: perturbation changed nothing')
    # single-parameter vs full context
    for n in ['bh_capacity_bps', 'haps_csi', 'leo_full_rate_bps', 'sensing_interference_w', 'reward']:
        single = Context(base, seed, 'rain').get(n)
        if not np.array_equal(single, ref[n]): errors.append(f'{n}: single-parameter run differs from full context')
    return errors


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dynamic', action='store_true', help='also run perturbation/consistency checks')
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT.parents[1]))
    errors, warnings, graph, cfg_reads = static_audit()
    for w in warnings: print('WARN ', w)
    for e in errors: print('ERROR', e)
    print(f'static: {len(REG)} parameters, {len(errors)} errors, {len(warnings)} warnings')
    if a.dynamic and not errors:
        derr = dynamic_audit(graph, cfg_reads)
        for e in derr: print('ERROR', e)
        print(f'dynamic: {len(derr)} errors'); errors += derr
    sys.exit(1 if errors else 0)
