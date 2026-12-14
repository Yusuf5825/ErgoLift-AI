"""Static result figures, separate from the playback clock."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter

COLORS={'lift_supported':'#16854e','lowering_supported':'#276cc7','uncertain':'#b67812'}
LABELS={'lift_supported':'Kaldırma','lowering_supported':'İndirme','uncertain':'Belirsiz'}
NAMES={'squat':'Squat','semi_squat':'Semi-squat','stoop':'Stoop'}


def figure(w,h):
    fig,ax=plt.subplots(figsize=(w,h),facecolor='#ffffff')
    ax.set_facecolor('#ffffff')
    for spine in ax.spines.values(): spine.set_color('#b7cebd')
    ax.tick_params(colors='#557464',labelsize=9)
    ax.xaxis.label.set_color('#557464'); ax.yaxis.label.set_color('#557464')
    ax.title.set_color('#17382e')
    ax.grid(axis='y',color='#b7cebd',alpha=.45); ax.set_axisbelow(True)
    return fig,ax


def finish(fig):
    fig.tight_layout(pad=1.4)
    return fig


def timeline(full):
    ids=list(full['people']); fig,ax=figure(11,max(2.1,.5*len(ids)+1.5))
    for i,tid in enumerate(ids):
        for e in full['people'][tid]['events']:
            d=e['object_verification']['decision']; a,b=e['start_sec'],e['end_sec']
            ax.barh(i,b-a,left=a,height=.48,color=COLORS[d],alpha=.85)
            if b-a>=full['frames']/full['fps']*.06:
                text=('Teknik belirsiz' if e.get('technique_ambiguous') else NAMES.get(e.get('prediction'),'Teknik?')) if d=='lift_supported' else LABELS[d]
                ax.text((a+b)/2,i,text,ha='center',va='center',fontsize=8,color='#f4f8f3')
    ax.set_yticks(range(len(ids)),[f'ID {x}' for x in ids]); ax.invert_yaxis()
    ax.set_xlim(0,full['frames']/full['fps']); ax.set_xlabel('Video zamanı (sn)')
    ax.legend(handles=[Patch(color=c,label=LABELS[d]) for d,c in COLORS.items()],loc='upper center',bbox_to_anchor=(.5,1.25),ncol=3,frameon=False,labelcolor='#17382e',fontsize=9)
    return finish(fig)


def class_counts(counts):
    fig,ax=figure(6,2.8)
    bars=ax.bar(list(counts),list(counts.values()),color='#16854e',width=.55)
    ax.bar_label(bars,color='#17382e',padding=3)
    ax.set_ylabel('Adet'); ax.set_ylim(0,max(1,max(counts.values(),default=0))+0.8)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True)); ax.tick_params(axis='x',labelrotation=10)
    return finish(fig)


def probabilities(e):
    fig,ax=figure(6,2.8)
    keys=list(NAMES); vals=[100*e['probabilities'].get(k,0) for k in keys]
    bars=ax.bar([NAMES[k] for k in keys],vals,color=['#16854e' if k==e.get('prediction') else '#527ca5' for k in keys],width=.6)
    ax.bar_label(bars,labels=[f'{v:.1f}%' for v in vals],padding=3,color='#17382e')
    ax.set_ylim(0,112); ax.set_yticks([0,25,50,75,100]); ax.yaxis.set_major_formatter(PercentFormatter(100)); ax.set_ylabel('Softmax')
    return finish(fig)


def attention(e):
    fig,ax=figure(6,2.8); a=np.asarray(e['attention'],float); x=np.linspace(0,100,len(a))
    ax.plot(x,a,color='#1973b6',label='Attention',lw=2); ax.axhline(1/len(a),color='#557464',ls='--',label='Eşit ağırlık')
    ax.set_xlim(0,100); ax.set_ylim(bottom=0); ax.set_xlabel('Hareket ilerlemesi (%)'); ax.set_ylabel('Ağırlık')
    ax.legend(frameon=False,labelcolor='#17382e',fontsize=8)
    return finish(fig)


def trajectory(e,full):
    fig,ax=figure(10,3); fps=full['fps']; lo,hi=e['start_frame'],e['end_frame']
    evidence=e['object_verification'].get('evidence',[]); relevant={str(x['object_track']) for x in evidence if 'object_track' in x}
    palette=['#1973b6','#16854e','#b84179','#b67812','#a6a5ff']
    observed=False
    for j,(oid,obs) in enumerate(full['object_tracks'].items()):
        rows=[(f,(b[1]+b[3])/2) for f,b,c in obs if lo<=f<=hi]; rows.sort()
        if not rows: continue
        observed=True; t=[]; y=[]; prev=None
        for f,cy in rows:
            if prev is not None and (f-prev)/fps>.25: t.append(np.nan); y.append(np.nan)
            t.append(f/fps); y.append(cy); prev=f
        strong=str(oid) in relevant
        ax.plot(t,y,marker='.',ms=3,lw=2 if strong else 1,color=palette[j%len(palette)] if strong else '#9aabc1',alpha=1 if strong else .35,label=f'Nesne {oid}' if strong else None)
    for x in evidence:
        if 'first_frame' in x and 'last_frame' in x:
            ax.axvspan(x['first_frame']/fps,x['last_frame']/fps,color=COLORS['lift_supported' if x.get('vertical_rise',0)>0 else 'lowering_supported'],alpha=.10)
    if not observed: ax.text(.5,.5,'Bu adayda nesne gözlemi yok',transform=ax.transAxes,ha='center',color='#557464')
    ax.set_xlim(e['start_sec'],max(e['end_sec'],e['start_sec']+.01)); ax.invert_yaxis(); ax.set_xlabel('Video zamanı (sn)'); ax.set_ylabel('Nesne merkezi Y (piksel)')
    if ax.get_legend_handles_labels()[0]: ax.legend(frameon=False,labelcolor='#17382e',fontsize=8)
    return finish(fig)
