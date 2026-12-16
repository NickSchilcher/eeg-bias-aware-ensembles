import json, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=json.load(open('robust_results.json'))['E4_poolsize']
V=json.load(open('topk_valrank_results.json'))['rank_on_validation (held-out)']
K=[2,5,10,20,36,52]; x=range(len(K))
val=[V[str(k)]['test'] for k in K]
lrE=[R[str(k)]['lr'] for k in K]; catE=[R[str(k)]['cat_fixedHP'] for k in K]; avgE=[R[str(k)]['plain_avg'] for k in K]
TXT='#1f1f1f'; SEC='#5e5e5e'; GRID='#e6e6e6'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.edgecolor':'#9c9c9c','axes.labelcolor':TXT,'xtick.color':SEC,'ytick.color':SEC})
fig,ax=plt.subplots(figsize=(6.3,3.7),dpi=300)
ax.grid(axis='y',color=GRID,lw=0.6); ax.set_axisbelow(True)
for s in ('top','right'): ax.spines[s].set_visible(False)
ax.axhline(82.48,color='#9c9c9c',lw=1,ls=(0,(4,3)),zorder=1)
kw=dict(lw=2,ms=5,mec='white',mew=1,zorder=3)
ax.plot(x,lrE,color='#f47230',ls=(0,(5,2.5)),marker='o',**kw)
ax.plot(x,catE,color='#00b894',ls=(0,(5,2.5)),marker='s',**kw)
ax.plot(x,avgE,color='#f2a600',ls=(0,(5,2.5)),marker='^',**kw)
ax.plot(x,val,color='#257de0',ls='-',marker='o',**dict(kw,lw=2.4,ms=6,zorder=4))
ax.plot([0],[V['2']['test']],marker='D',ms=7,color='#257de0',mec='white',mew=1.2,zorder=5,ls='none')
ax.annotate('Pool size also chosen\non validation: 82.95',xy=(0,82.95),xytext=(0.08,76.6),fontsize=7.5,color=TXT,
            arrowprops=dict(arrowstyle='-',color=SEC,lw=0.8,shrinkB=4))
ax.text(1.55,84.2,'LR, ranked on validation',fontsize=7.5,color=TXT,fontweight='bold',ha='left',va='center')
ax.text(2.0,86.05,'LR, ranked on session E (bound)',fontsize=7.5,color=TXT,ha='left',va='center')
ax.text(2.2,76.4,'Plain average, ranked on session E (bound)',fontsize=7.5,color=TXT,ha='left',va='center')
ax.text(4.95,81.9,'Two-model baseline 82.48',fontsize=7.5,color=SEC,ha='right',va='center')
ax.set_xticks(list(x)); ax.set_xticklabels(K)
ax.set_xlabel('Pool size k (top-k members)'); ax.set_ylabel('Session-E BAC (%)')
ax.set_ylim(67.5,87.5); ax.set_xlim(-0.25,len(K)-1+0.25)
import matplotlib.lines as ml
h=[ml.Line2D([],[],color='#257de0',lw=2.4,marker='o',ms=5,label='LR stack, members ranked on validation'),
   ml.Line2D([],[],color='#f47230',lw=2,ls=(0,(5,2.5)),marker='o',ms=5,label='LR stack, ranked on session E (bound)'),
   ml.Line2D([],[],color='#00b894',lw=2,ls=(0,(5,2.5)),marker='s',ms=5,label='CatBoost stack, ranked on session E (bound)'),
   ml.Line2D([],[],color='#f2a600',lw=2,ls=(0,(5,2.5)),marker='^',ms=5,label='Plain average, ranked on session E (bound)'),
   ml.Line2D([],[],color='#9c9c9c',lw=1,ls=(0,(4,3)),label='Two-model validation-selected baseline (82.48)')]
ax.legend(handles=h,loc='upper center',frameon=False,fontsize=7.2,ncol=2,bbox_to_anchor=(0.5,-0.16),columnspacing=1.6,handlelength=3)
fig.subplots_adjust(left=0.09,right=0.98,top=0.97,bottom=0.30)
fig.savefig('figS3.png',dpi=300,facecolor='white')
