from pathlib import Path
import numpy as np
import pandas as pd
import os,sys,importlib.util
peer=Path(os.environ.get("TURBINIS_CALC",Path(__file__).resolve().parents[3]/'Turbinis-Curs'/'General Calc'))
sys.path.insert(0,str(peer))
from modules.geometry.vinogradov import fit_section
from shapely.geometry import Polygon
from shapely.affinity import translate
base=Path(__file__).resolve().parent
angles=np.loadtxt(base/'angles.csv',skiprows=1,delimiter=',')
def par(i,g,ba,z=None):
 q=i%5/4;rot=i>=5
 z=z or (36 if rot else 31)
 a,b=angles[i%5] if rot else (90.,16.962161985860533)
 ti,t=np.pi*(105+2*q*np.array([18,20] if rot else [17.5,18.3]))/z
 p=dict(bax=ba/1000,beta_in_metal=a,beta_out_actual_flow=b,pitch=t/1000,rLE=(np.interp(q,[0,.25,.5,.75,1],[.9,.9,.8,.65,.6]) if rot else .7)/1000,rTE=np.interp(q,[0,.5,1],[.79,.67,.54])/2000,trailing_wedge_deg=5 if rot else 7,height_in=.018 if rot else .0175,height_out=.020 if rot else .0183)
 return p, ['РК' if rot else 'СА',z,100*q,ti,t,a,b,g,ba,ba/np.sin(np.radians(g))]
