"""Build our six Wang sections; run with dependencies in requirements.txt."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from shapely import maximum_inscribed_circle
from shapely.geometry import Polygon
from ezdxf import zoom
from profiles import SOURCE, ROOT, section, check_profile, trace, Curve, SECTION_NAMES
from drawing import Sheet, verify_dxf


def transform_for(p, offset):
    sign = 1 if p['row']=='СА2' else -1
    def transform(xy):
        a = np.asarray(xy)-p['le']
        return offset+np.stack([sign*a[...,1], -a[...,0]],axis=-1)
    return transform


def build():
    data=[]; checks=[]; chords=[]
    cad=Sheet()
    cad.doc.layers.new('THICKNESS',dxfattribs={'color':3})
    for p in SOURCE['sections']:
        curves=section('Wang',p)
        result=check_profile('Wang',p,curves)
        # Verify curvature continuity at the cubic/quartic throat join.
        u,v=curves[:2]
        def jet(c,end):
            a=c.points; n=len(a)-1
            if end: return n*(a[-1]-a[-2]), n*(n-1)*(a[-1]-2*a[-2]+a[-3])
            return n*(a[1]-a[0]),n*(n-1)*(a[2]-2*a[1]+a[0])
        du,ddu=jet(u,True);dv,ddv=jet(v,False)
        curvature=lambda a,b: (a[0]*b[1]-a[1]*b[0])/np.linalg.norm(a)**3
        np.testing.assert_allclose(du/np.linalg.norm(du),dv/np.linalg.norm(dv),atol=1e-10)
        np.testing.assert_allclose(curvature(du,ddu),curvature(dv,ddv),atol=1e-10)
        ring=Polygon(trace(curves,1500))
        assert ring.is_valid
        mic=maximum_inscribed_circle(ring,tolerance=.00001)
        center=np.array(mic.coords[0]);radius=mic.length
        checks.append(dict(row=p['row'],section=SECTION_NAMES[p['section']//2],
            throat_target_mm=result[3],clearance_mm=result[4],thickness_target_mm=result[5],
            thickness_actual_mm=2*radius,max_circle_center_axial_circumferential_mm=center.tolist(),
            throat_curvature_jump=float(curvature(du,ddu)-curvature(dv,ddv)),valid=True))
        data.append((p,curves,center,radius))
        offset=np.array([25+60*(p['section']//2),60 if p['row']=='СА2' else 0])
        tf=transform_for(p,offset)
        for c in curves:cad.profile(c,tf,1 if p['row']=='СА2' else -1)
        le,te=tf(p['le']),tf(p['te']);chords.append((le,te))
        cad.line(le,te,'CHORD')
        cad.ms.add_circle(tf(center),radius,dxfattribs={'layer':'THICKNESS'})
        cad.ms.add_text(f"{p['row']} / {SECTION_NAMES[p['section']//2]}",dxfattribs={'height':2,'layer':'NOTES'}).set_placement(offset+[-14,6])
        cad.ms.add_text(f"ba={p['te'][0]:.3f} b={np.linalg.norm(p['te']):.3f} t={p['pitch_mm']:.3f}",dxfattribs={'height':1.3,'layer':'NOTES'}).set_placement(offset+[-17,-25])
    zoom.extents(cad.ms,factor=1.1)
    dxf=ROOT/'ST_Wang_all_sections.dxf';cad.doc.saveas(dxf)
    verify_dxf(dxf,[(p,c) for p,c,_,_ in data],chords)
    (ROOT/'verification.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf8')
    # Editable control points and edge arcs, in local mm.
    serial=[]
    for p,curves,center,r in data:
        cc=[]
        for c in curves:
            if isinstance(c,Curve):cc.append(dict(type='bezier',points_mm=c.points.tolist()))
            else:cc.append(dict(type='arc',center_mm=c.center.tolist(),radius_mm=c.radius,start_rad=c.start,end_rad=c.end))
        serial.append(dict(row=p['row'],section=p['section'],curves=cc))
    (ROOT/'wang_curves.json').write_text(json.dumps(serial,ensure_ascii=False,indent=2),encoding='utf8')
    plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42})
    pdf=ROOT/'ST_Wang_sections.pdf'
    with PdfPages(pdf) as pages:
        fig,axes=plt.subplots(2,3,figsize=(420/25.4,297/25.4))
        fig.subplots_adjust(left=.035,right=.98,top=.88,bottom=.16,wspace=.10,hspace=.60)
        fig.suptitle('Силовая турбина • πк = 5 • построение по Wang',fontsize=20,y=.975)
        fig.text(.5,.925,'Наши размеры и углы • 6 сечений • зелёная окружность — максимальная вписанная',ha='center',fontsize=12)
        for ax,(p,curves,center,r) in zip(axes.flat,data):
            tf=transform_for(p,np.zeros(2))
            for i,c in enumerate(curves):
                z=tf(c.trace(np.linspace(0,1,400)))
                ax.plot(z[:,0],z[:,1],color='#17649a' if i<2 else '#202d37',lw=1.6)
            z=tf(np.array([p['le'],p['te']]))
            ax.plot(z[:,0],z[:,1],color='#a0a9b0',ls='--',lw=.8)
            ax.add_patch(plt.Circle(tf(center),r,fill=False,color='#188b70',lw=1))
            ax.set_aspect('equal');ax.set_xlim(-16,16);ax.set_ylim(-22,2)
            ax.axis('off');ax.set_title(f"{p['row']} — {SECTION_NAMES[p['section']//2]}",fontsize=14,pad=3)
            text=(f"bₐ = {p['te'][0]:.3f}   b = {np.linalg.norm(p['te']):.3f}   t = {p['pitch_mm']:.3f} мм\n"
                  f"Углы металла: {p['in_metal']:.2f}° / {p['out_metal']:.2f}°\n"
                  f"Кромки: Ø{2*p['r_le_mm']:.3f} / Ø{2*p['r_te_mm']:.3f} мм\n"
                  f"Горло: {p['throat_mm']:.3f}   Dmax = {2*r:.3f} мм")
            ax.text(.5,-.05,text,transform=ax.transAxes,ha='center',va='top',fontsize=10,linespacing=1.5)
        fig.text(.035,.015,'Геометрическая проверка пройдена. Аэродинамический пересчёт не выполнялся. DXF: 1 единица = 1 мм.',fontsize=10)
        pages.savefig(fig);fig.savefig(ROOT/'ST_Wang_all_sections.png',dpi=150);plt.close(fig)
        p,curves,center,r=data[3]
        fig,ax=plt.subplots(figsize=(11.69,8.27))
        tf=transform_for(p,np.zeros(2))
        for c in curves:
            z=tf(c.trace(np.linspace(0,1,500)))
            ax.plot(z[:,0],z[:,1],color='#155e91',lw=2)
            ax.plot(z[:,0]+p['pitch_mm'],z[:,1],color='#a5adb4',lw=1)
        ax.add_patch(plt.Circle(tf(center),r,fill=False,color='#188b70',lw=1.5))
        ax.plot(*tf(center),'+',color='#188b70')
        ax.set_aspect('equal');ax.grid(alpha=.2)
        ax.set_xlabel('Окружная координата, мм');ax.set_ylabel('Осевая координата (вниз по потоку), мм')
        ax.set_title('РК СТ • корень • Wang\n'+f"bₐ={p['te'][0]:.3f} мм; b={np.linalg.norm(p['te']):.3f} мм; горло={p['throat_mm']:.3f} мм")
        fig.text(.5,.025,f'Центр Dmax: {center[0]:.3f} мм от входной плоскости; {center[1]:.3f} мм влево от центра входной кромки.',ha='center',fontsize=10)
        fig.tight_layout(rect=(0,.06,1,1));pages.savefig(fig);fig.savefig(ROOT/'RK_root_Wang.png',dpi=170);plt.close(fig)
    print(json.dumps(checks,ensure_ascii=False,indent=2))
    print(dxf);print(pdf)


if __name__=='__main__':build()
