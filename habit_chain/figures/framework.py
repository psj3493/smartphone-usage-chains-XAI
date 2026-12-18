import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.5})
fig,ax=plt.subplots(figsize=(15.5,6.4)); ax.set_xlim(0,110); ax.set_ylim(0,42); ax.axis('off')
INK='#191919'; SUB='#222222'; ACC='#257de0'; LIGHT='#eef4fc'; GR='#f4f4f4'
def box(x,y,w,h,title,lines,fc=GR,ec='#bbbbbb'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.3,rounding_size=1.2',fc=fc,ec=ec,lw=1))
    ax.text(x+w/2,y+h-2.4,title,ha='center',va='top',fontsize=14.0,fontweight='bold',color=INK)
    ax.text(x+w/2,y+h-6.0,'\n'.join(lines),ha='center',va='top',fontsize=12.5,color=SUB,linespacing=1.4)
def arrow(x0,y0,x1,y1): ax.annotate('',xy=(x1,y1),xytext=(x0,y0),arrowprops=dict(arrowstyle='-|>',color='#888888',lw=1.2))
box(1,22,19,18,'Data',['78 adults, 35 days','14-day baseline','21-day intervention','App logs + survey'])
box(23.5,22,20,18,'Indicators',['Hourly use by category','App transitions','Screen checks','(Table 1)'])
box(47,22,19,18,'Prediction model',['24 h × 49 variables','→ next-hour use','Transformer','Participant-level CV'])
box(69,22,21,18,'Multivariate\ntime-series SHAP',['','Factor × time-span','effects (5 factors)'],fc=LIGHT,ec=ACC)
for a,b in [(20.3,24),(43.3,47),(66.3,70)]: arrow(a+0.4,31,b-0.4,31)
box(92.5,29,16.5,11,'RQ1',['Which factors drive','next-hour use?'])
box(92.5,15.5,16.5,11,'RQ2',['Who responds?','(preintervention)'])
box(92.5,2,16.5,11,'RQ3',['What changes','during intervention?'])
for y in [34.5,21,7.5]: arrow(89.6,31,92.1,y)
box(24,2,42,15,'Comparison variables',['Response type (3 types)','Overdependence (SAS) level, habit (SRHI)','Sex, age, occupation'])
box(70,2,19,15,'Cross-check',['Log-based indicators','outside the model'])
arrow(60,17.4,72,21.6); arrow(79.5,21.6,79.5,17.4)
fig.savefig('fig/fig0_framework.png',dpi=300,bbox_inches='tight'); print('ok')
