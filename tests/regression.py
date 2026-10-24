"""Run actual M1/M3/M4 calculations and check raw components against paper data."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]


def main():
    (ROOT/'runs').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='grtm-regression-', dir=ROOT/'runs') as temp:
        for model in ['M1','M3','M4']:
            out=Path(temp)/model
            subprocess.run([sys.executable,str(ROOT/'grtm.py'),'run','--model',model,
                            '--index','0','--output',str(out)],check=True)
            comparison=json.loads((out/'comparison.json').read_text())
            if not all(v<=1e-6 for v in comparison.values()):
                raise RuntimeError(f'{model}: reference mismatch: {comparison}')
            if json.loads((out/'result.json').read_text())['mode_cap_reached']:
                raise RuntimeError(f'{model}: mode cap reached')
    print('PASS: 3 executable cases, all raw components and H/V within rtol=1e-6.')


if __name__=='__main__':
    main()
