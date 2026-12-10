"""Independent ST hub diameter experiment; original notebook is read-only."""
import ast
import contextlib
import copy
import io
import json
import math
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

BASE_NOTEBOOK = Path(__file__).with_name('turbine_manual_calculator.ipynb')


def load_model():
    # Prefer SciPy in Jupyter; fallback is used only for the numerical CLI check.
    try:
        from scipy.optimize import root_scalar
    except ImportError:
        import types
        verifier = ast.parse(Path(__file__).with_name('verify_turbine_numeric.py').read_text(encoding='utf-8'))
        function = next(n for n in verifier.body if isinstance(n, ast.FunctionDef) and n.name == 'root_scalar')
        fallback = {'SimpleNamespace': types.SimpleNamespace}
        exec(compile(ast.Module(body=[function], type_ignores=[]), 'secant_fallback', 'exec'), fallback)
        root_scalar = fallback['root_scalar']
    ns = dict(np=np, pd=pd, math=math, copy=copy, warnings=warnings,
              root_scalar=root_scalar, display=lambda *args: None)
    notebook = json.loads(BASE_NOTEBOOK.read_text(encoding='utf-8'))
    with contextlib.redirect_stdout(io.StringIO()):
        for cell in notebook['cells']:
            if cell['cell_type'] != 'code':
                continue
            source = ''.join(cell['source'])
            if source.startswith('s, rt, rs, history, hard_checks, desired_checks ='):
                break
            tree = ast.parse(source)
            tree.body = [node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
            exec(compile(tree, 'baseline_definitions', 'exec'), ns)

    original_solver = ns['solve_stage_on_curve']

    def robust_solver(inp, G, D_hub, y_target, alpha1, alpha2, n_guess):
        last_error = None
        for factor in (1.0, 0.9, 1.1, 0.8, 1.2):
            try:
                return original_solver(inp, G, D_hub, y_target, alpha1, alpha2, n_guess*factor)
            except ValueError as error:
                last_error = error
        raise last_error

    ns['solve_stage_on_curve'] = robust_solver

    def transition_geometry(tk, st):
        # Both contours may change with independent hub diameters.
        clearance = ns['COEF']['delta_mm']/1000
        angle = ns['COEF']['duct_angle_deg']
        outer_in = tk['D_hub']/2 + tk['l2'] + clearance
        outer_out = st['D_hub']/2 + st['l1']
        inner_in, inner_out = tk['D_hub']/2, st['D_hub']/2
        length = max(abs(outer_out-outer_in), abs(inner_out-inner_in))/math.tan(math.radians(angle))
        length = max(length, 1e-9)
        return dict(length=length,
                    angle=math.degrees(math.atan2(max(abs(outer_out-outer_in), abs(inner_out-inner_in)), length)),
                    outer_angle=math.degrees(math.atan2(outer_out-outer_in, length)),
                    inner_angle=math.degrees(math.atan2(inner_out-inner_in, length)))

    def evaluate_curve_design(design, G, n_tk=None, n_st=None):
        t, q = design['TK'], design['ST']
        tk = ns['solve_stage_on_curve'](ns['TK_IN'], G, design['D_hub_mm']/1000,
                                       t['uc0'], t['alpha1'], t['alpha2'], n_tk or t['n_guess'])
        ns['add_long_term_strength'](tk, 'TK')
        st = ns['solve_stage_on_curve'](ns['st_inlet'](tk), G, design['D_hub_ST_mm']/1000,
                                       q['uc0'], q['alpha1'], q['alpha2'], n_st or q['n_guess'])
        ns['add_long_term_strength'](st, 'ST')
        return tk, st

    ns.update(transition_geometry=transition_geometry, evaluate_curve_design=evaluate_curve_design)
    return ns


def sweep_diameters(diameters=(72.9, 85.0, 95.0, 105.0, 115.0)):
    ns = load_model()
    rows, results = [], {}
    for diameter in diameters:
        design = copy.deepcopy(ns['MANUAL_DESIGN'])
        design['D_hub_ST_mm'] = float(diameter)
        design['ST']['n_guess'] *= design['D_hub_mm']/diameter
        try:
            _, tk, st, history, hard, desired = ns['couple_curve_design'](
                design, G0=ns['G_INITIAL'], update_cycle=False)
            duct = ns['transition_geometry'](tk, st)
            mass_error = abs(st['G']-ns['N_ST']/st['LT'])/st['G']
            rows.append({
                'Dвт СТ, мм': diameter, 'Dср РК СТ, мм': 1000*st['D2'],
                'n СТ, об/мин': st['n'], 'n ТК, об/мин': tk['n'],
                'G, кг/с': st['G'], 'N СТ, кВт': st['N']/1000,
                'ηл СТ': st['eta_l'], 'η* СТ': st['eta_tot'],
                'l СА СТ, мм': 1000*st['l1'], 'l РК СТ, мм': 1000*st['l2'],
                'σ СТ, МПа': st['sigma'], 'σ ТК, МПа': tk['sigma'],
                'ρ корень СТ': st['rho_root'], 'c2 СТ, м/с': st['c2'],
                'M c1 СТ (среднее)': st['M_c1'], 'M w2 СТ (среднее)': st['M_w2'],
                'L перехода, мм': 1000*duct['length'],
                'угол РК СТ (с зазором СА), °': st['gamma'],
                'угол наружного контура, °': duct['outer_angle'],
                'угол внутреннего контура, °': duct['inner_angle'],
                'невязка мощности': mass_error,
                'ограничения выполнены': all(hard.values()) and mass_error < 1e-5,
                'отклонения': '; '.join(k for k, value in hard.items() if not value),
            })
            results[float(diameter)] = dict(tk=tk, st=st, design=design, history=history, hard=hard)
            print(f'Dвт СТ={diameter:g} мм: n={st["n"]:.0f} об/мин', flush=True)
        except (ValueError, OverflowError, ZeroDivisionError) as error:
            rows.append({'Dвт СТ, мм': diameter, 'ограничения выполнены': False,
                         'отклонения': str(error)})
            print(f'Dвт СТ={diameter:g} мм: {error}', flush=True)
    return pd.DataFrame(rows).set_index('Dвт СТ, мм'), results


if __name__ == '__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    table, results = sweep_diameters()
    print(table.round(5).to_string())
