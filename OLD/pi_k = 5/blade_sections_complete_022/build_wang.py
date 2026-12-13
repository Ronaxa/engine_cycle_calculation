"""Build our six Wang sections; run with dependencies in requirements.txt."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from shapely import maximum_inscribed_circle
from shapely.geometry import Polygon, Point
from ezdxf import zoom
from profiles import SOURCE, ROOT, section, check_profile, trace, Curve, SECTION_NAMES
from drawing import Sheet, verify_dxf
from constrained_root import root_section, verify_root
from profiles import reference_geometry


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
    cad.doc.layers.new('NEIGHBOR',dxfattribs={'color':8})
    cad.doc.layers.new('TANGENTS',dxfattribs={'color':4})
    for p in SOURCE['sections']:
        extended=p.get('construction')=='extended_Wang_piecewise_G2'
        curves=root_section(p) if extended else section('Wang',p)
        joins=verify_root(p,curves) if extended else []
        result=check_profile('Wang',p,curves)
        # Verify curvature continuity at the cubic/quartic throat join.
        u,v=curves[1:3] if extended else curves[:2]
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
        measured_center=center.copy();measured_radius=radius
        if extended:
            # The shallow thickness peak makes the numeric MIC centre ill-conditioned.
            # Use the exact prescribed contact pair, and separately bound global MIC size.
            center=np.array([.22*p['te'][0],p['fitted_handles'][8]])
            radius=p['max_thickness_mm']/2
            assert ring.contains(Point(center))
            assert Point(center).distance(ring.boundary)>=radius-.00001
            assert abs(2*measured_radius-p['max_thickness_mm'])<.0002
        checks.append(dict(row=p['row'],section=SECTION_NAMES[p['section']//2],
            throat_target_mm=result[3],clearance_mm=result[4],thickness_target_mm=result[5],
            thickness_actual_mm=2*radius,max_circle_center_axial_circumferential_mm=center.tolist(),
            numerical_MIC_diameter_mm=2*measured_radius,numerical_MIC_center_mm=measured_center.tolist(),
            throat_curvature_jump=float(curvature(du,ddu)-curvature(dv,ddv)),additional_G2_jumps=joins,
            thickness_axial_fraction=float(center[0]/p['te'][0]),valid=True))
        data.append((p,curves,center,radius))
        offset=np.array([25+60*(p['section']//2),60 if p['row']=='СА2' else 0])
        tf=transform_for(p,offset)
        for c in curves:cad.profile(c,tf,1 if p['row']=='СА2' else -1)
        originals=list(cad.ms)[-len(curves):]
        for ent in originals:
            other=ent.copy();other.dxf.layer='NEIGHBOR';other.translate(p['pitch_mm'],0,0);cad.ms.add_entity(other)
        a,d,b,e,h,ts,tp,us,up,th,_,_=reference_geometry(p)
        for pt,tan in [(a,ts),(d,tp),(b,us),(e,up),(h,th)]:
            cad.line(tf(pt-1.2*tan),tf(pt+1.2*tan),'TANGENTS')
        le,te=tf(p['le']),tf(p['te']);chords.append((le,te))
        cad.line(le,te,'CHORD')
        cad.ms.add_circle(tf(center),radius,dxfattribs={'layer':'THICKNESS'})
        cad.ms.add_text(f"{p['row']} / {SECTION_NAMES[p['section']//2]}",dxfattribs={'height':2,'layer':'NOTES'}).set_placement(offset+[-14,6])
        cad.ms.add_text(f"ba={p['te'][0]:.3f} b={np.linalg.norm(p['te']):.3f} t={p['pitch_mm']:.3f}",dxfattribs={'height':1.3,'layer':'NOTES'}).set_placement(offset+[-17,-25])
    zoom.extents(cad.ms,factor=1.1)
    dxf=ROOT/'ST_all_six_sections_022.dxf';cad.doc.saveas(dxf)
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
    pdf=ROOT/'ST_all_six_sections_022.pdf'
    with PdfPages(pdf) as pages:
        fig,axes=plt.subplots(2,3,figsize=(420/25.4,297/25.4))
        fig.subplots_adjust(left=.035,right=.98,top=.88,bottom=.16,wspace=.10,hspace=.60)
        fig.suptitle('Силовая турбина • πк = 5 • шесть сечений',fontsize=20,y=.975)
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
        fig.text(.035,.02,'На основе Wang; корень РК дополнен участками Безье для Dmax на 0,22 bₐ. Коэффициенты подобраны для наших данных.',fontsize=9)
        fig.text(.035,.006,'Геометрия проверена. Аэродинамический пересчёт не выполнялся. DXF: 1 единица = 1 мм.',fontsize=9)
        pages.savefig(fig);fig.savefig(ROOT/'ST_all_six_sections_022.png',dpi=160);plt.close(fig)
        for index,(p,curves,center,r) in enumerate(data):
            fig,(ax,info)=plt.subplots(1,2,figsize=(11.69,8.27),gridspec_kw={'width_ratios':[1.4,1]})
            tf=transform_for(p,np.zeros(2));extended=p.get('construction') is not None
            for c in curves:
                z=tf(c.trace(np.linspace(0,1,500)))
                ax.plot(z[:,0],z[:,1],color='#155e91',lw=1.7)
                ax.plot(z[:,0]+p['pitch_mm'],z[:,1],color='#b4bcc3',lw=.8)
            ax.add_patch(plt.Circle(tf(center),r,fill=False,color='#188b70',lw=1.3))
            ax.plot(*tf(center),'+',color='#188b70')
            chord=tf(np.array([p['le'],p['te']]))
            ax.plot(chord[:,0],chord[:,1],ls='--',color='#a0a9b0',lw=.8)
            a,d,b,e,h,ts,tp,us,up,th,_,_=reference_geometry(p)
            for pt,tan in [(a,ts),(d,tp),(b,us),(e,up),(h,th)]:
                z=tf(np.array([pt-1.2*tan,pt+1.2*tan]))
                ax.plot(z[:,0],z[:,1],lw=.7,color='#bd7d32')
            for y in [0,-p['te'][0],-center[0]]:ax.axhline(y,color='#bac5c9',lw=.6,ls='--')
            ax.set_aspect('equal');ax.grid(alpha=.15)
            ax.set_xlabel('Окружная координата, мм');ax.set_ylabel('Осевая координата, мм (поток вниз)')
            info.axis('off')
            lines=[f"Осевая ширина bₐ: {p['te'][0]:.3f} мм",f"Хорда b: {np.linalg.norm(p['te']):.3f} мм",
                   f"Шаг t: {p['pitch_mm']:.3f} мм",f"Кромки Øвх / Øвых: {2*p['r_le_mm']:.3f} / {2*p['r_te_mm']:.3f} мм",
                   f"Угол металла на входе: {p['in_metal']:.3f}°",f"Угол металла на выходе: {p['out_metal']:.3f}°",
                   f"Входной / выходной клин: {p['wedge_in']:.3f}° / {p['wedge_out']:.3f}°",
                   f"Горло: {p['throat_mm']:.3f} мм",f"Максимальная окружность: Ø{2*r:.3f} мм",
                   '', 'Центр окружности в локальной системе:',f"x = {center[0]:.3f} мм вниз от входной плоскости",
                   f"y = {center[1]:.3f} мм по окружности",f"x / bₐ = {center[0]/p['te'][0]:.5f}",'',
                   'Синий — профиль; серый — соседний профиль.', 'Зелёный — максимальная окружность.', 'Охра — касательные к контуру.']
            info.text(.02,.95,'\n'.join(lines),va='top',fontsize=10,linespacing=1.8)
            note='Корень РК: дополнительные кубические участки; сопряжения G2. Центр задан на 0,22 bₐ.' if extended else 'Схема Wang: кубические корытце и передняя спинка, полином 4-й степени на задней спинке.'
            fig.suptitle(f"{p['row']} • {SECTION_NAMES[p['section']//2]} • параметры построения",fontsize=17)
            fig.text(.5,.035,note,ha='center',fontsize=9)
            fig.text(.5,.012,'У РК положительное локальное y направлено на рисунке влево; у СА — вправо. Размеры в мм.',ha='center',fontsize=9)
            fig.tight_layout(rect=(0,.12,1,.95));pages.savefig(fig)
            fig.savefig(ROOT/f'section_{index+1}.png',dpi=160);plt.close(fig)
    print(json.dumps(checks,ensure_ascii=False,indent=2))
    print(dxf);print(pdf)


if __name__=='__main__':build()
