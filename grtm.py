"""Portable build, explicit-budget run and paper convergence controller (stdlib only)."""
from pathlib import Path
import argparse
from array import array
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
COMPONENTS = ('Hpsv', 'Hsh', 'Vpsv')
NODE_TOL = 1e-4
ETA_TOLS = (5e-3, 1e-3, 1e-4)


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def environment(threads=1):
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(('GRTM_', 'OMP_'))}
    env.update(OMP_NUM_THREADS=str(threads), OMP_DYNAMIC='FALSE', GRTM_XI_MODE='off',
               GRTM_FREQ_ROOT_SEED='off', GRTM_SW_REFINEMENT='adaptive_first',
               GRTM_SCALAR_REUSE='on', GRTM_BW_CACHE='off', GRTM_SW_SEARCH='bounded')
    return env


def executable(name):
    p = ROOT / 'build' / name / (name + ('.exe' if os.name == 'nt' else ''))
    if not p.is_file():
        raise RuntimeError('Build first: python grtm.py build')
    return p


def build(args):
    compiler = shutil.which(args.compiler)
    if compiler is None:
        raise RuntimeError('GNU Fortran not found; add its bin directory to PATH or use --compiler.')
    compiler = str(Path(compiler).resolve())
    flags = ['-O3', '-ffp-contract=off', '-ffree-line-length-none', '-fopenmp']
    env = dict(os.environ)
    env['PATH'] = str(Path(compiler).parent) + os.pathsep + env.get('PATH', '')
    records = []
    for name, source in [('grtm_hvsr', 'full_driver.f90'), ('body', 'body_driver.f90')]:
        d = ROOT / 'build' / name
        d.mkdir(parents=True, exist_ok=True)
        src = ROOT / 'src' / source
        exe = d / (name + ('.exe' if os.name == 'nt' else ''))
        command = [compiler, *flags, str(src), '-o', str(exe)]
        result = subprocess.run(command, cwd=d, env=env, capture_output=True, timeout=300)
        (d / 'build.log').write_bytes(result.stdout + result.stderr)
        result.check_returncode()
        records.append(dict(target=name, source_sha256=sha(src), executable_sha256=sha(exe), flags=flags))
    version = subprocess.check_output([compiler, '--version'], env=env, text=True).splitlines()[0]
    dump(ROOT / 'build/build.json', dict(compiler=version, targets=records))
    print('Built full-field and body-only executables:', version)


def model_data(name):
    models = json.loads((ROOT / 'models/models.json').read_text(encoding='utf-8'))['models']
    return next(m for m in models if m['name'] == name or m['name'].split('_')[0] == name)


def reference(name, index):
    with (ROOT / 'reference/accepted.csv').open(encoding='utf-8') as f:
        return next(r for r in csv.DictReader(f) if r['model'] == name and int(r['index']) == index)


def select_input(args):
    if args.model_file:
        m = json.loads(args.model_file.read_text(encoding='utf-8'))
        if not isinstance(m, dict) or not isinstance(m.get('name'), str) or not m.get('layers'):
            raise ValueError('Custom model needs name and layers')
        for i, layer in enumerate(m['layers']):
            if len(layer) != 4 or not all(isinstance(x,(int,float)) and math.isfinite(x) for x in layer):
                raise ValueError('Each layer requires four finite numbers: thickness, Vp, Vs, density')
            h,vp,vs,rho=layer
            if vp <= vs or vs <= 0 or rho <= 0 or (i < len(m['layers'])-1 and h <= 0):
                raise ValueError('Solid layers require Vp>Vs>0, density>0, finite-layer thickness>0')
        if m['layers'][-1][0] != 0:
            raise ValueError('Final halfspace thickness must be zero')
        if args.frequency is None:
            raise ValueError('--frequency is required with --model-file')
    else:
        m = model_data(args.model)
    if args.frequency is not None:
        return m, args.frequency, None
    r = reference(m['name'], args.index)
    return m, float(r['f']), r


def write_input(model, frequency, modes, folder):
    header = (ROOT / 'models/header.txt').read_text(encoding='utf-8')
    text = header.format(fmin=format(frequency, '.17g'), fmax=format(frequency, '.17g'),
                         nf=1, mode_limit=f'{modes} {modes}', nly=len(model['layers']))
    depth = 0.0
    for i, (h, vp, vs, rho) in enumerate(model['layers'], 1):
        text += f'{i} {depth:.6f} {rho/1000:.4f} {vs/1000:.6f} {vp/1000:.6f}\n'
        depth += h / 1000
    (folder / 'model.input').write_text(text, encoding='ascii')
    (folder / 'frequencies.txt').write_text(f'{frequency:.17g}\n', encoding='ascii')


def invoke(name, folder, arguments=(), env=None, timeout=3600):
    exe = executable(name)
    start = time.perf_counter()
    with (folder / 'stdout.log').open('wb') as out, (folder / 'stderr.log').open('wb') as err:
        result = subprocess.run([str(exe), *arguments], cwd=folder, env=env or environment(),
                                stdout=out, stderr=err, timeout=timeout)
    if result.returncode:
        detail = (folder / 'stderr.log').read_text(encoding='utf-8', errors='replace')[-2000:]
        raise RuntimeError(f'{name} failed in {folder}:\n{detail}')
    return dict(seconds=time.perf_counter()-start, executable_sha256=sha(exe))


def full(model, f, modes, n, eta, folder, modal_only=False, threads=1):
    folder.mkdir(parents=True, exist_ok=False)
    write_input(model, f, modes, folder)
    env = environment(threads)
    env.update(GRTM_BW_NK=str(n), GRTM_BW_ETA=format(eta, '.17g'),
               GRTM_PAPER_FREQUENCIES='frequencies.txt',
               GRTM_PAPER_MODAL_ONLY='1' if modal_only else '0')
    metadata = invoke('grtm_hvsr', folder, ['model.input', 'hvsr.txt', 'linear', 'disp'], env)
    values = array('d')
    values.frombytes((folder / 'greens.bin').read_bytes())
    if len(values) != 11 or not all(math.isfinite(x) for x in values):
        raise RuntimeError('Invalid full-field output')
    # Mode cap exhaustion is a diagnostic, not a completeness guarantee.
    mode_file = folder / f'surface_mode_green{modes}.txt'
    indices = [int(s.split()[1]) for s in mode_file.read_text().splitlines()
               if s.strip() and not s.startswith('#')]
    if indices and max(indices) >= modes:
        metadata['mode_cap_reached'] = True
    else:
        metadata['mode_cap_reached'] = False
    surface = list(values[5:8])  # single-horizontal PSV, SH, vertical PSV
    body = list(values[8:11])
    result = dict(f=f, N=n, eta=eta, modes=modes, surface=surface, body=body,
                  HV=values[2], HV_RMS=values[2]/math.sqrt(2), **metadata)
    dump(folder / 'result.json', result)
    return result


def body(model, f, n, eta, folder):
    folder.mkdir(parents=True, exist_ok=False)
    write_input(model, f, 1000, folder)
    (folder / 'cases.txt').write_text(f'{f:.17g} {n} {eta:.17g}\n', encoding='ascii')
    metadata = invoke('body', folder)
    vals = [float(x) for x in (folder / 'body.txt').read_text().split()]
    if len(vals) != 8 or not all(math.isfinite(x) for x in vals) or any(x >= 0 for x in vals[5:8]):
        raise RuntimeError('Nonfinite or nonphysical body output')
    result = dict(f=f, N=n, eta=eta, **dict(zip(COMPONENTS, vals[5:8])), **metadata)
    dump(folder / 'result.json', result)
    return result


def vector(record):
    return [float(record[k]) for k in COMPONENTS]


def relative(new, old):
    return max((abs(a / b - 1) if b != 0 else (0.0 if a == 0 else float('inf')))
               for a, b in zip(new, old))


def hv(v):
    if not all(math.isfinite(x) for x in v) or v[2] == 0 or (v[0]+v[1])/v[2] <= 0:
        raise ValueError('Invalid spectral ratio')
    return math.sqrt(2 * (v[0] + v[1]) / v[2])


def changes(new, old, surface):
    nt = [a+b for a, b in zip(new, surface)]
    ot = [a+b for a, b in zip(old, surface)]
    return (relative(new, old), relative(nt, ot), abs(hv(nt)/hv(ot)-1))


def run(args):
    m, f, r = select_input(args)
    if r is None and (args.nodes is None or args.eta is None):
        raise ValueError('An arbitrary frequency requires explicit --nodes and --eta for a fixed-budget run')
    result = full(m, f, args.modes, args.nodes if args.nodes is not None else int(r['N']),
                  args.eta if args.eta is not None else float(r['eta']), args.output.resolve(), threads=args.threads)
    comparison = None
    if r is not None:
        comparison = dict(HV_relative=abs(result['HV']/float(r['HV'])-1),
                      surface_relative=relative(result['surface'], [float(r['surface_'+k]) for k in COMPONENTS]),
                      body_relative=relative(result['body'], [float(r['body_'+k]) for k in COMPONENTS]))
        dump(args.output / 'comparison.json', comparison)
    print(json.dumps(dict(result=result, reference_difference=comparison), indent=2))
    print('Fixed budget only; this command does not establish convergence.')


def converge(args):
    m, f, r = select_input(args)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    modal = full(m, f, args.modes, 500, 1e-5, out / 'surface', modal_only=True, threads=args.threads)
    if modal['mode_cap_reached']:
        raise RuntimeError('Mode cap reached; increase --modes before convergence assessment')
    surface = modal['surface']
    summary = dict(model=m['name'], index=args.index if r is not None else None, f=f, accepted=False, sequences=[],
                   surface=surface, scope='Body convergence conditional on the computed surface-mode set')
    dump(out / 'convergence.json', summary)
    upper = None
    for eta in (1e-5, 1e-6, 1e-7):
        trace, passes, previous = [], 0, None
        seq = dict(eta=eta, trace=trace, converged=False)
        summary['sequences'].append(seq)
        n = 8000
        while n <= args.max_nodes:
            v = body(m, f, n, eta, out / f'eta_{eta:g}_N_{n}')
            trace.append(v)
            if previous is not None:
                v['changes'] = changes(vector(v), vector(previous), surface)
                passes = passes+1 if max(v['changes']) <= NODE_TOL else 0
            previous = v
            dump(out / 'convergence.json', summary)
            print(f'{m["name"]} f={f:.8g} eta={eta:g} N={n} consecutive={passes}', flush=True)
            if passes >= 2:
                nn = body(m, f, (13*n)//10+1, eta, out / f'eta_{eta:g}_N_{(13*n)//10+1}_check')
                check = changes(vector(nn), vector(v), surface)
                seq.update(nonnested=nn, nonnested_changes=check)
                if max(check) <= NODE_TOL:
                    seq.update(converged=True, final=v)
                    break
            n *= 2
        if not seq['converged']:
            summary['reason'] = 'Node budget exhausted before convergence'
            dump(out / 'convergence.json', summary)
            raise RuntimeError(summary['reason'])
        if upper is not None:
            delta = changes(vector(seq['final']), vector(upper['final']), surface)
            summary['eta_changes'] = delta
            if all(x <= tol for x, tol in zip(delta, ETA_TOLS)):
                total = [a+b for a, b in zip(vector(seq['final']), surface)]
                summary.update(accepted=True, N=seq['final']['N'], eta=eta,
                               HV=hv(total), HV_RMS=hv(total)/math.sqrt(2), reason='passed')
                dump(out / 'convergence.json', summary)
                print('Accepted:', json.dumps({k:summary[k] for k in ['N','eta','HV','HV_RMS']}))
                return
        upper = seq
    summary['reason'] = 'Damping refinement unresolved at eta=1e-7'
    dump(out / 'convergence.json', summary)
    raise RuntimeError(summary['reason'])


def verify(args):
    if sys.flags.optimize:
        raise RuntimeError('Verification must run without python -O so assertions remain enabled')
    manifest = json.loads((ROOT / 'MANIFEST.json').read_text(encoding='utf-8'))
    for name, digest in manifest.items():
        if sha(ROOT / name) != digest:
            raise RuntimeError('Checksum mismatch: ' + name)
    core = (ROOT/'src/grtm_hvsr.f90').read_text(encoding='utf-8').split('\nprogram grtm_hvsr')[0].strip()
    for source, program in [('full_driver.f90','grtm_hvsr'),('body_driver.f90','body_convergence')]:
        modules = (ROOT/'src'/source).read_text(encoding='utf-8').split('\nprogram '+program)[0].strip()
        if modules != core:
            raise RuntimeError('Numerical module mismatch: ' + source)
    history = json.loads((ROOT / 'reference/convergence_history.json').read_text(encoding='utf-8'))
    with (ROOT / 'reference/accepted.csv').open(encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 500 or len(history) != 500:
        raise RuntimeError('Expected five complete 100-point grids')
    for m in json.loads((ROOT / 'models/models.json').read_text(encoding='utf-8'))['models']:
        rr = sorted((r for r in rows if r['model']==m['name']), key=lambda r:int(r['index']))
        frequencies = [float(x) for x in (ROOT/'models'/m['name']/'frequencies.txt').read_text().split()]
        if [int(r['index']) for r in rr] != list(range(100)) or [float(r['f']) for r in rr] != frequencies:
            raise RuntimeError('Incomplete or mismatched frequency grid')
    for row, h in zip(rows, history):
        assert (row['model'], int(row['index'])) == (h['model'], h['index'])
        surface = [float(row['surface_'+k]) for k in COMPONENTS]
        seqs = h['sequences']
        for s in seqs:
            trace = s['trace']
            assert len(trace) >= 3
            for old, new in zip(trace[-3:-1], trace[-2:]):
                assert new['N'] == 2*old['N']
                assert new['f'] == float(row['f']) and new['eta'] == s['eta']
                assert max(changes(vector(new), vector(old), surface)) <= NODE_TOL
        upper, lower = seqs[0]['trace'][-1], seqs[1]['trace'][-1]
        assert lower['N'] == int(row['N']) and lower['eta'] == float(row['eta'])
        assert vector(lower) == [float(row['body_'+k]) for k in COMPONENTS]
        assert h['nonnested']['N'] == 13*lower['N']//10+1
        assert max(changes(vector(h['nonnested']), vector(lower), surface)) <= NODE_TOL
        assert all(x <= t for x,t in zip(changes(vector(lower),vector(upper),surface),ETA_TOLS))
        total = [a+b for a,b in zip(surface,vector(lower))]
        assert relative(total,[float(row['total_'+k]) for k in COMPONENTS]) <= 1e-13
        assert abs(hv(total)/float(row['HV'])-1) <= 1e-13
        assert row['accepted'] == 'True'
    print(f'PASS: {len(manifest)} file hashes, exact grids, 500 node/eta/non-nested checks and HV reconstructions.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    p = subs.add_parser('build'); p.add_argument('--compiler', default='gfortran'); p.set_defaults(func=build)
    p = subs.add_parser('verify'); p.set_defaults(func=verify)
    for name, func in [('run',run),('converge',converge)]:
        p = subs.add_parser(name)
        p.add_argument('--model', default='M1')
        p.add_argument('--model-file', type=Path, help='Custom JSON: name and layers in SI units')
        p.add_argument('--frequency', type=float, help='Explicit frequency in Hz instead of archived index')
        p.add_argument('--index', type=int, default=0, choices=range(100), metavar='0..99')
        p.add_argument('--modes', type=int, default=1000)
        p.add_argument('--threads', type=int, default=1)
        p.add_argument('--output', type=Path, required=True)
        if name=='run':
            p.add_argument('--nodes', type=int); p.add_argument('--eta', type=float)
        else:
            p.add_argument('--max-nodes', type=int, default=32768000)
        p.set_defaults(func=func)
    args = parser.parse_args()
    if getattr(args,'modes',1) <= 0 or getattr(args,'threads',1) <= 0:
        parser.error('Modes and threads must be positive')
    if getattr(args,'nodes',None) is not None and args.nodes < 10:
        parser.error('--nodes must be at least 10')
    if getattr(args,'eta',None) is not None and (not math.isfinite(args.eta) or args.eta <= 0):
        parser.error('--eta must be positive and finite')
    if getattr(args,'frequency',None) is not None and (not math.isfinite(args.frequency) or args.frequency <= 0):
        parser.error('--frequency must be positive and finite')
    if getattr(args,'max_nodes',8000) < 8000:
        parser.error('--max-nodes must be at least 8000')
    args.func(args)


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, ValueError, StopIteration, subprocess.SubprocessError, FileExistsError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(1)
