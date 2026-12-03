from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
O=Path(__file__).resolve().parent
D=O.parents[2]/'visual/data'
H=.03125
plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none','path.simplify':False,'svg.hashsalt':'SDR_REV54','font.size':9,'axes.spines.top':False,'axes.spines.right':False})
C=['#214e6c','#ab492b','#6a4c7e','#353a40']
S=['-','--','-.',':']
ARCH=['CAND_MARKET_LIKE','CAND_COORDINATED_LIKE']
FORMS=['P0','P1','P2','B1']

def masks(v,a,t):
    with np.load(D/f'event_nodes_{v}_{a}_{t}.npz') as z:
        return z['t'],np.unpackbits(z['joint_mean'],axis=0,count=3201).astype(bool),np.unpackbits(z['joint_all4'],axis=0,count=3201).astype(bool)

def render():
    iv=pd.read_csv(D/'all_intervals.csv')
    m=pd.read_csv(D/'all_episode_metrics.csv')
    fig,axs=plt.subplots(1,4,figsize=(10,4.5),sharex=True,layout='constrained')
    for v,ax,style,color in zip(FORMS,axs,S,C):
        a=ARCH[0]; t=400
        _,_,strict=masks(v,a,t)
        sub=iv[(iv.variant==v)&(iv.arch==a)&(iv.tau==t)&(iv.criterion=='all4')]
        mm=m[(m.variant==v)&(m.arch==a)&(m.tau==t)&(m.criterion=='all4')].sort_values('policy_id')
        assert np.array_equal(mm.y100.to_numpy(),strict[-1,1:]) and np.array_equal(mm.ever.to_numpy(),strict[:,1:].any(axis=0))
        ids=sorted(set(sub.policy_id),reverse=True)
        labels=[]
        for i,p in enumerate(ids):
            col=int(p[1:])
            runs=sub[sub.policy_id==p]
            assert runs.theta_p.nunique()==1 and runs.s_g.eq(0).all()
            rate=runs.theta_p.iloc[0]
            assert rate==col//13*0.025 or np.isclose(rate,col//13*0.025)
            assert col%13==0
            labels.append(f'{rate*100:g}'+'%')
            seq=np.r_[False,strict[:,col],False].astype(int)
            lo=np.flatnonzero(np.diff(seq)==1)
            hi=np.minimum(np.flatnonzero(np.diff(seq)==-1),3200)
            assert list(lo)==[round(x/H) for x in runs.entry_right] and np.array_equal((hi-lo)*H,runs.duration)
            assert np.array_equal(runs.terminal, (hi==3200) & strict[-1,col])
            for s,e,f in zip(lo,hi,runs.terminal):
                if v=='B1' and p=='p091':
                    ax.annotate('0.28 years',xy=((s+e)*H/2,i),xytext=(18,i+.46),fontsize=7,ha='left',va='center',arrowprops=dict(arrowstyle='-',lw=.7,color='.4'),annotation_clip=False)
                ax.plot([s*H,e*H],[i,i],ls=style,color=color,lw=2.0,solid_capstyle='butt')
                if f: ax.scatter([e*H],[i],marker='o',s=12,color=color,zorder=3,clip_on=False)
        ax.set(title=v,yticks=range(len(ids)),yticklabels=labels,xlim=(0,100),xticks=(0,50,100),xlabel='Time (years)')
        ax.grid(axis='x',alpha=.15)
    fig.supylabel('Private reinvestment rate',fontsize=9)
    fig.suptitle('Joint gains in cumulative indices in all four scenarios\nMarket configuration (A), 400-year initial resource endowment\nPublic reinvestment rate: 0%',fontsize=11)
    assert iv[(iv.variant=='B1')&(iv.arch==ARCH[0])&(iv.tau==400)&(iv.policy_id=='p091')&(iv.criterion=='all4')].duration.iloc[-1]==.28125

    name='Fig06_test_a_episode_timeline_EN'
    fig.savefig(O/f'{name}.svg',metadata={'Date':None})
    fig.savefig(O/f'{name}.png',dpi=320,metadata={'Software':'Matplotlib'})
    plt.close(fig)

if __name__=='__main__':
    render()
