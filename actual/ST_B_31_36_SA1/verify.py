from sheet1 import *
from modules.dxf.profiles import edge_chord,profile_metal_edges
if __name__=='__main__':
    os.chdir(base)
    df=pd.read_csv('check.csv')
    old=pd.read_csv('../ST_B_31_36_refined_v4_B/inputs.csv')
    np.testing.assert_allclose(inputs.iloc[:,[8]].values,old.iloc[:,[8]].values)
    f=pd.read_csv('sections.csv')
    ref=pd.read_csv('../ST_B_31_36_refined_v4_B/sections.csv')
    pd.testing.assert_frame_equal(f[f.section!="SA_0"],ref[ref.section!="SA_0"])
    np.testing.assert_allclose(df['Ø вход мм'],[1.4]*5+[1.8,1.8,1.6,1.3,1.1])
    assert df.iloc[0]["Dmax мм"]<3.01
    assert np.gcd(31,36)==1
    st=flow()
    for i in range(10):
        p=profile(i)
        b,gamma= edge_chord(profile_metal_edges(p)[0])
        df.loc[i,"γ по хорде °"]=gamma
        df.loc[i,"Вход потока °"]=p["beta_in_flow"]
        if i>=5:
            r,r2=inputs.iloc[i,3:5].to_numpy(dtype=float)*36/(2000*np.pi)
            ua=np.interp(r,st["r"],st["ca"])+np.interp(r2,st["r2"],st["ca2"])
            ut=np.interp(r,st["r"],st["cu"])+np.interp(r2,st["r2"],st["cu2"])-(r+r2)*st["rpm"]*np.pi/30
            beta_m=np.degrees(np.arctan2(ua,abs(ut)))
            blade=p["vinogradov_section"].blade
            dx,dy=blade.trailing_edge.center-blade.leading_edge.center
            np.testing.assert_allclose([np.degrees(np.arctan2(dx,abs(dy))),df.loc[i,"Установка"]],inputs.iloc[i,7],atol=1e-7,rtol=0)
            df.loc[i,"βm °"]=beta_m
        df.loc[i,'b на листе мм']=b
        df.loc[i,'t/b на листе']=1000*p['pitch']/b
        df.loc[i,'t/b расчёт']=p['pitch']/p['chord']
        df.loc[i,'Расширение %']=100*(p['max_reduced_expansion']-1)
        assert abs(p['angle_error_deg'])<1e-6
    print(df[['Затылочный угол °','t/b расчёт','t/b на листе','Расширение %']].round(4))
    df['t/b расчёт в диапазоне']=df['t/b расчёт'].between(.7,.85)
    df['t/b на листе в диапазоне']=df['t/b на листе'].between(.7,.85)
    df.to_csv('audit.csv',index=False,encoding='utf-8-sig')
