"""Explore ST speed without modifying notebook inputs."""
import contextlib
import copy
import io
import pathlib
import sys

sys.stdout.reconfigure(encoding='utf-8')
scope = {}
source = pathlib.Path('verify_turbine_numeric.py').read_text(encoding='utf-8')
source = source.replace("sys.stdout.reconfigure(encoding='utf-8')", '')
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(source, 'verify_turbine_numeric.py', 'exec'), scope)
ns = scope['namespace']
rows = []
for y in (0.52, 0.54, 0.56, 0.58, 0.60):
    for alpha in (18.0, 20.0, 22.6, 25.0):
        design = copy.deepcopy(ns['MANUAL_DESIGN'])
        design['ST'].update(uc0=y, alpha1=alpha)
        try:
            _, tk, st, history, hard, desired = ns['couple_curve_design'](
                design, G0=ns['rt']['G'], update_cycle=False)
            rows.append(dict(y=y, alpha=alpha, n=st['n'], eta=st['eta_l'],
                             sigma_ST=st['sigma'], sigma_TK=tk['sigma'],
                             rho_root=st['rho_root'], l1=1000*st['l1'], l2=1000*st['l2'],
                             c2=st['c2'], power_W=st['G']*st['LT'],
                             G=st['G'], n_TK=tk['n'],
                             failed='; '.join(k for k,v in hard.items() if not v)))
        except (ValueError, OverflowError, ZeroDivisionError) as error:
            print('No solution', y, alpha, type(error).__name__)
df = ns['pd'].DataFrame(rows).sort_values('n')
print(df.round(4).to_string(index=False))
