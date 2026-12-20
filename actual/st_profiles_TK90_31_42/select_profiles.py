"""Recalculate the trial 31/42 profiles with axial inlet to the power turbine."""
from pathlib import Path
import contextlib
import io
import json
import sys

import numpy as np
import pandas as pd

base = Path(__file__).resolve().parent
sys.path.insert(0, str(base.parent / 'st_profiles_31_42'))
import profile_st as geometry
geometry.base = base


def flow():
    source = json.loads((base.parent / 'manual_TK90_trial.ipynb').read_text())
    model = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for c in source['cells']:
            if c['cell_type'] == 'code':
                exec(''.join(c['source']), model)
            if 'coarse' in model and 'st' in model:
                break
    assert model['aa'] == 90 and np.all(model['tk']['cu2'] == 0)
    return model


def select(m):
    st = m['st']
    q = np.linspace(0, 1, 1601)
    clearance = m['RADIAL_CLEARANCE']
    hub = m['d']/2000
    frames = []
    for row, count, h1, h2 in [
        ('СА', m['Z_SA'], m['h2'], m['hs']),
        ('РК', m['Z_RK'], m['hs']-clearance, m['h4']-clearance),
    ]:
        rin, rout = hub + h1*q, hub + h2*q
        ti, to = 2000*np.pi*rin/count, 2000*np.pi*rout/count
        if row == 'СА':
            inlet = np.full_like(q, m['aa'])
            outlet = np.interp(rout, st['r'], st['alpha1'])
            width = 11.4 - .3*q
        else:
            inlet = np.interp(rin, st['r'], st['beta1'])
            outlet = np.interp(rout, st['r2'], st['beta2'])
            width = m['ST_RK_ROOT_MM'] - 1.0*q
        diff = inlet - outlet
        gamma = 70 - .127*diff - .0041*diff**2
        chord = width / np.sin(np.deg2rad(gamma))
        assert np.all(np.diff(width)<0)
        for t in (ti,to):
            assert np.all((.70 <= t/chord) & (t/chord <= .85))
        print(row, 'b/t', (chord/to).min(), (chord/ti).max())
        frames.append(pd.DataFrame({'Венец':row,'Z':count,'Высота, %':100*q,
            't вх, мм':ti,'t вых, мм':to,'Угол потока вх, °':inlet,'Угол потока вых, °':outlet,
            'γ, °':gamma,'bₐ, мм':width,'b, мм':chord}).iloc[::400])
    return pd.concat(frames, ignore_index=True)


if __name__ == '__main__':
    source = select(flow())
    df, shapes = geometry.calculate(source)
    source.to_csv(base/'inputs.csv', index=False)
    geometry.export(df, shapes)
    for cascade in (False, True):
        geometry.sheet(df, shapes, cascade)
    print(df[['Венец','Высота %','Ширина мм','Горло мм','Площадь мм²']])
