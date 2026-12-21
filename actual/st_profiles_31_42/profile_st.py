"""ST sections in mm. Positive x downstream, positive y towards rotor exit swirl in relative frame."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from shapely.geometry import Polygon
from shapely.affinity import translate
from shapely.ops import nearest_points
base=Path(__file__).resolve().parent
def vec(a):
    a=np.deg2rad(a)
    return np.stack((np.cos(a),np.sin(a)),axis=-1)
def bez(a,b,i,j,k,l,n):
    u,v=vec(i),vec(j)
    di,dj=np.linalg.solve(np.column_stack((u,v)),b-a)
    t=np.linspace(0,1,n)[:,None]
    return (1-t)**3*a+3*(1-t)**2*t*(a+di*k*u)+3*t*t*(1-t)*(b-dj*l*v)+t**3*b
def sections(source):
    for idx,row in enumerate(source.values):
        name,z,q,ti,t,ain,out,g,ba,b=row
        le=1.1-.006*q if name=='РК' else .7
        te=np.interp(q,[0,50,100],[.79,.67,.54])/2
        yield idx,ba,g,ain,out,t,le,te
def build(params,k,w=20,l=None,pk=.6,pl=.6,n=301):
    # Edge circles, cubic Bezier walls tangent to the inlet/outlet wedges.
    idx,ba,g,ain,out,t,le,te=params
    a=np.array([le,0.])
    b=np.array([ba-te,-(ba-te-le)/np.tan(np.deg2rad(g))])
    i,j=90-ain, out-90
    entry=a+le*vec(np.linspace(i-w/2-90,i+w/2-270,n))
    exit=b+te*vec(np.linspace(j-3.5+90,j+3.5-90,n))
    su=bez(entry[-1],exit[0],i+w/2,j-3.5,k,k if l is None else l,n)
    pr=bez(entry[0],exit[-1],i-w/2,j+3.5,pk,pl,n)
    points=np.vstack([entry[:-1],su[:-1],exit[:-1],pr[::-1]])
    poly=Polygon(points)
    other=translate(poly,yoff=t)
    return poly.distance(other),poly,other,points,su,pr,a,b

def design(p):
    idx,ba,g,ain,out,t,le,te=p
    u=(idx%5)/4
    rotor=idx>=5
    # Trial wedge and tangent length factors. Tune suction side for geometric throat.
    wedge=40-30*u if rotor else 20
    factor=.34+.65*u**.68 if rotor else .76
    goal=t*vec(out)[1]
    def shape(k,n):
        return build(p,k,wedge,pk=factor,pl=factor,n=n)
    k=brentq(lambda v:shape(v,241)[0]-goal,.38,.99)
    return shape(k,601),wedge,factor,k

def calculate(source=None):
    result=[]
    records=[]
    if source is None:
        source=pd.read_csv(base/'inputs.csv')
    assert list(source['Z'])==[31]*5+[42]*5
    assert list(source['Высота, %'])==[0,25,50,75,100]*2
    for p in sections(source):
        idx,width,g,inlet,outlet,t,r1,r2=p
        (gap,poly,other,pts,su,pr,a,b),w,f,k=design(p)
        row='СА' if idx<5 else 'РК'
        q=(idx%5)*25
        ti=source.iloc[idx,3]
        adjacent=translate(poly,yoff=ti)
        assert poly.is_valid and poly.disjoint(other) and poly.disjoint(adjacent)
        assert abs(gap-t*vec(outlet)[1])<.001
        assert abs(poly.bounds[0])<1e-4 and abs(poly.bounds[2]-width)<1e-4
        np.testing.assert_allclose(np.linalg.norm(pts[:601]-a,axis=1),r1,atol=1e-8)
        np.testing.assert_allclose(np.linalg.norm(pts[1200:1801]-b,axis=1),r2,atol=1e-8)
        assert np.all(np.diff(su[:,0])>0) and np.all(np.diff(pr[:,0])>0)
        target=.055 if idx<5 else .07
        top=.06 if idx==5 else .04
        rec={'Венец':row,'Высота %':q,'Ширина мм':width,'Хорда мм':width/vec(g)[1],
            'Ø вход мм':2*r1,'Ø выход мм':2*r2,'r1/ba':r1/width,'Ø вход мин мм':.06*width,
            'Ø вход макс мм':2*top*width,'Вход в ориентире':.03<=r1/width<=top,
            'Выход 0.5–1.6 мм':.5<=2*r2<=1.6,'Площадь мм²':poly.area,
            'Шаг выход мм':t,'Горло мм':gap,'Мин. зазор при входном шаге мм':poly.distance(adjacent),
            's2/a':2*r2/gap,'Ориентир s2/a':target,'Угол входа':inlet,'Угол выхода':outlet,
            'Установка':g,'Клин вход':w,'Клин выход':7,'k спинки':k,'k корыта':f}
        records.append(rec)
        result.append((pts,a,b,np.array([pt.coords[0] for pt in nearest_points(poly,other)])))
    return pd.DataFrame(records),result

def sheet(df,shapes,cascade=False):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    plt.rcParams.update({'svg.fonttype':'path','font.family':'DejaVu Sans'})
    fig=plt.figure(figsize=(15,10.8),facecolor='white')
    ink='#122e47'; muted='#4b6378'; accent='#c45317'
    def label(x,y,s,size=13,c=ink,bold=False,align='center'):
        fig.text(x,y,s,ha=align,va='center',color=c,fontsize=size,weight='bold' if bold else 'normal')
    def fmt(x):return f'{x:.2f}'.replace('.',',')
    label(.04,.953,'Силовая турбина   /   '+('Межлопаточные каналы' if cascade else 'Профили лопаток'),24,ink,True,'left')
    label(.96,.953,f"СА  {int(df.iloc[0].get('Z',31))}     •     РК  {int(df.iloc[-1].get('Z',42))}     /     мм",15,muted,True,'right')
    for j,title in enumerate(['Втулка   /   0 %','Середина   /   50 %','Периферия   /   100 %']):
        label(.221+j*.302,.889,title,16,ink,True)
    for k in range(2):
        col=['#125792','#007565'][k]
        y=.48-.395*k
        label(.043,y+.208,['СА','РК'][k],20,col,True)
        for j in range(3):
            idx=k*5+j*2
            r=df.iloc[idx]
            pts,a,b,gap=shapes[idx]
            pitch=r['Шаг выход мм']
            def xy(arr):
                arr=np.array(arr)
                return np.stack((arr[...,1]*(1 if k else -1),-arr[...,0]),axis=-1)
            x=.073+j*.302
            ax=fig.add_axes([x,y+.074,.296,.301])
            ax.set_aspect('equal'); ax.set_facecolor('#f2f7fa')
            ax.set_xticks([]);ax.set_yticks([])
            for sp in ax.spines.values():sp.set_visible(False)
            mid=xy(pts).min(0)/2+xy(pts).max(0)/2
            ext=32 if cascade else 16
            ax.set_xlim(mid[0]-ext,mid[0]+ext)
            ax.set_ylim(mid[1]-.735*ext,mid[1]+.735*ext)
            if cascade:
                for off in [-pitch,pitch]:
                    ax.fill(*xy(pts+[0,off]).T,fc='#d8e6ee',ec='#89a3b8',lw=1)
            ax.fill(*xy(pts).T,fc=col,ec=ink,lw=1)
            if cascade:
                ax.plot(*xy(gap).T,'o-',color=accent,lw=2.2,ms=4)
            else:

                for center,diam in [(a,r['Ø вход мм']),(b,r['Ø выход мм'])]:
                    ax.add_patch(Circle(xy(center),diam/2,fc='#ffcf86',ec=ink,lw=.7))
            if cascade:
                line='t = '+fmt(pitch)+'     a = '+fmt(r['Горло мм'])
                sub='s₂ / a = '+fmt(100*r['s2/a'])+' %'
            else:
                line='Ø вх '+fmt(r['Ø вход мм'])+'      Ø вых '+fmt(r['Ø выход мм'])
                sub='bₐ = '+fmt(r['Ширина мм'])+'     F = '+fmt(r['Площадь мм²'])+' мм²'
            label(x+.148,y+.049,line,13,col,True)
            label(x+.148,y+.022,sub,12,muted)
    label(.04,.039,'Поток сверху вниз   •   '+('Оранжевый отрезок — горло при выходном шаге. Плоская решётка.' if cascade else 'Скругления кромок выделены цветом. Все сечения в одном масштабе.'),12,muted,False,'left')
    label(.96,.039,'Эскиз   /   ЖС6К',12,ink,True,'right')
    for ext in ['png','svg']:
        fig.savefig(base/(('cascade' if cascade else 'profiles')+'.'+ext),dpi=160)
    plt.close(fig)

def export(df,shapes):
    import ezdxf
    doc=ezdxf.new('R2010');doc.units=4
    m=doc.modelspace()
    for name,color in [('SURFACE',5),('EDGES',1),('LABEL',7)]:
        doc.layers.add(name,color=color)
    df.to_csv(base/'check.csv',index=False,encoding='utf-8-sig',float_format='%.7f')
    rows=[]
    for i,(pts,a,b,gap) in enumerate(shapes):
        r=df.iloc[i]
        name=('SA' if i<5 else 'RK')+'_'+str(i%5*25)
        shift=np.array([32*(i%5),-34*(i//5)])
        m.add_text(name,height=1.4,dxfattribs={'layer':'LABEL'}).set_placement(shift+[0,9])
        for curve in (pts[600:1201],pts[1800:]):
            m.add_lwpolyline(curve+shift,dxfattribs={'layer':'SURFACE'})
        for arc,center in [(pts[:601],a),(pts[1200:1801],b)]:
            v=arc[[0,-1]]-center
            end,start=np.degrees(np.arctan2(v[:,1],v[:,0]))
            m.add_arc(center+shift,np.linalg.norm(v[0]),start,end,dxfattribs={'layer':'EDGES'})
        rows.append(pd.DataFrame(dict(section=name,x_mm=pts[:,0],y_mm=pts[:,1])))
    pd.concat(rows).to_csv(base/'sections.csv',index=False,float_format='%.8f')
    doc.set_modelspace_vport(height=75,center=(75,-20))
    doc.saveas(base/'ST_31_42.dxf')
    assert not ezdxf.readfile(base/'ST_31_42.dxf').audit().errors

if __name__=='__main__':
    df,shapes=calculate()
    export(df,shapes)
    for cascade in [False,True]:sheet(df,shapes,cascade)
