import pandas as pd, geopandas as gpd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np
from shapely.geometry import Point
from matplotlib.colors import Normalize
g=gpd.read_file('geo/g/IDN_adm_2_kabkota.json'); g=g[g.HASC_2.fillna('').str.startswith('ID.JI')].copy()
def key(r):
    n=r.NAME_2.upper().strip()
    return 'KOTA BATU' if n=='BATU' else n
g['kabupaten_kota']=g.apply(key,axis=1)
kb=Point(112.165,-8.098).buffer(0.029)
g=pd.concat([g[['kabupaten_kota','geometry']],gpd.GeoDataFrame({'kabupaten_kota':['KOTA BLITAR'],'geometry':[kb]},crs=g.crs)],ignore_index=True).dissolve(by='kabupaten_kota').reset_index()
d=pd.read_csv('newmap/oof_baris.csv')
a=d[d.bulan_num.isin([11,12,1,2,3])].groupby('kabupaten_kota').prob_oof.mean().rename('p_basah')
b=d[d.bulan_num.isin([6,7,8,9])].groupby('kabupaten_kota').prob_oof.mean().rename('p_kering')
g=g.merge(a,on='kabupaten_kota').merge(b,on='kabupaten_kota'); print(len(g))
g[['kabupaten_kota','p_basah','p_kering']].sort_values('p_basah',ascending=False).to_csv('newmap/peta_musiman.csv',index=False)
cm=plt.get_cmap('YlOrRd'); nm=Normalize(0,0.8)
fig,axs=plt.subplots(2,1,figsize=(3.4,4.7),dpi=300)
for ax,c,t in zip(axs,['p_basah','p_kering'],['(a) November–Maret','(b) Juni–September']):
    g.plot(column=c,cmap=cm,norm=nm,edgecolor='#555',linewidth=0.25,ax=ax)
    ax.set_xlim(110.85,114.75); ax.set_ylim(-8.85,-6.7); ax.set_axis_off(); ax.set_title(t,fontsize=7.5,loc='left')
    ax.set_aspect('equal')
sm=plt.cm.ScalarMappable(norm=nm,cmap=cm); cb=fig.colorbar(sm,ax=axs,orientation='horizontal',fraction=0.04,pad=0.03,aspect=30)
cb.set_label('Rerata probabilitas banjir bulanan (out-of-fold)',fontsize=6.3); cb.ax.tick_params(labelsize=6)
fig.savefig('newmap/fig4.png',bbox_inches='tight',pad_inches=0.05); print('ok')
