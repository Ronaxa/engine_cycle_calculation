from sheet1 import *
from modules.dxf.profiles import edge_chord,profile_metal_edges
if __name__=='__main__':
    os.chdir(base)
    df=pd.read_csv('check.csv')
    old=pd.read_csv('../ST_B_31_36/inputs.csv')
    np.testing.assert_allclose(inputs.iloc[5:,8].values,old.iloc[5:,8].values)
    f=pd.read_csv('sections.csv')
    ref=pd.read_csv('../ST_B_31_36/sections.csv')
    pd.testing.assert_frame_equal(f[f.section.str.startswith('SA_')],ref[ref.section.str.startswith('SA_')])
    np.testing.assert_allclose(df['Ø вход мм'],[1.4]*5+[1.8,1.8,1.6,1.3,1.])
    assert np.all(np.diff(df['Dmax мм'].iloc[:5])<0)
    assert np.gcd(31,34)==1
    for i in range(10):
        p=profile(i)
        b,_=edge_chord(profile_metal_edges(p)[0])
        df.loc[i,'b на листе мм']=b
        df.loc[i,'t/b на листе']=1000*p['pitch']/b
        df.loc[i,'t/b расчёт']=p['pitch']/p['chord']
        df.loc[i,'Расширение %']=100*(p['max_reduced_expansion']-1)
        assert abs(p['angle_error_deg'])<1e-6
    print(df[['Затылочный угол °','t/b расчёт','t/b на листе','Расширение %']].round(4))
    df.to_csv('audit.csv',index=False,encoding='utf-8-sig')
