from pathlib import Path
import itertools,json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
O=Path(__file__).resolve().parents[1]
D=O.parents[2]/'visual/data'; H=.03125
plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none','path.simplify':False,'svg.hashsalt':'SDR_REV54','font.size':9,'axes.spines.top':False,'axes.spines.right':False})
C=['#214e6c','#ab492b','#6a4c7e','#353a40']
S=['-','--','-.',':']
ARCH=['CAND_MARKET_LIKE','CAND_COORDINATED_LIKE']
FORMS=['P0','P1','P2','B1']
def save(fig,name):
    name = {'guard_frequency_all14_FINAL':'S01','BOT_C_displacement_tau25':'S02','pareto_tau100_rev54_FINAL':'S06','BOT_A_tau100_FINAL':'S07','BOT_B_tau400_FINAL':'S08','extraction_rule_joint_comparison_FINAL':'S15'}[name]+'_EN'
    fig.savefig(O/'svg'/f'{name}.svg',metadata={'Date':None})
    fig.savefig(O/'png'/f'{name}.png',dpi=320,metadata={'Software':'Matplotlib'})
    plt.close(fig)
def masks(v,a,t):
    with np.load(D/f'event_nodes_{v}_{a}_{t}.npz') as z:
        return z['t'],np.unpackbits(z['joint_mean'],axis=0,count=3201).astype(bool),np.unpackbits(z['joint_all4'],axis=0,count=3201).astype(bool)
def plots():
    provenance=[]; checks={}; perturb=[]; trace=[]; all_counts=[]; spikes=[]
    for name,title in [('BOT_A_tau100','Investment policies with a 100-year resource endowment'),('BOT_B_tau400','Investment policies with a 400-year resource endowment'),('BOT_C_displacement_tau25','Energy displacement with a 25-year resource endowment')]:
        f=pd.read_csv(D/f'{name}.csv',float_precision='round_trip')
        control=f[(f.theta_p==0)&(f.s_g==0)&(f.model_version=='V9')].sort_values('t').set_index('t')
        isC='_C_' in name
        fields=['E_res','E_g','E_avail','Y'] if isC else ['Y','E_avail','w_n','w_e','delta_n','delta_e']
        labels={'Y':('Output','model units/year'),'E_avail':('Available energy','model units/year'),'E_res':('Fossil resource stock','model units'),'E_g':('Gross extraction','model units/year'),'w_n':('Instantaneous population score','index'),'w_e':('Instantaneous capital-owner score','index'),'delta_n':('Cumulative population index difference','index-years'),'delta_e':('Cumulative capital-owner index difference','index-years')}
        fig,axs=plt.subplots(len(fields)//2,2,figsize=(8.8,6 if isC else 7.6),sharex=True,layout='constrained')
        fig.suptitle(title+'\nMarket configuration (A) · scenario world-000',fontsize=12)
        dates=[]
        for i,(rid,x) in enumerate(f.groupby('run_id',sort=False)):
            x=x.sort_values('t').set_index('t')
            assert np.array_equal(x.index,np.arange(3201)*H) and x.world_id.eq('world-000').all()
            np.testing.assert_allclose(x.ResourceUse,x.E_g,atol=1e-13,rtol=0)
            np.testing.assert_allclose(np.diff(x.E_res),-H*x.ResourceUse.iloc[:-1],atol=2e-14,rtol=0)
            assert np.array_equal(x.U_n.values[:-1]+H*x.w_n.values[:-1],x.U_n.values[1:])
            assert np.array_equal(x.U_e.values[:-1]+H*x.w_e.values[:-1],x.U_e.values[1:])
            x=x.assign(delta_n=x.U_n-control.U_n,delta_e=x.U_e-control.U_e)
            policy=round(x.theta_p.iloc[0]*40)*13+round(x.s_g.iloc[0]*40)
            for field in fields:
                trace.append(dict(figure=name,source=f'{name}.csv',series=rid,variant='P0' if x.model_version.iloc[0]=='V9' else 'V9.1 displacement',archetype=x.archetype.iloc[0],world=x.world_id.iloc[0],policy_id=f'p{policy:03}',h=H,nodes=len(x),intervals=len(x)-1,field=field,unit=labels[field][1],method='left sum relative to own control' if field.startswith('delta') else 'archived node value',initial=x[field].iloc[0],terminal=x[field].iloc[-1],max_export_difference=0.0))
            label=('V9.1 · displacement' if x.model_version.iloc[0]!='V9' else 'V9 · baseline') if isC else ('Baseline' if i==0 else f'({x.theta_p.iloc[0]:.3f} / {x.s_g.iloc[0]:.3f})')
            for ax,k in zip(axs.flat,fields):
                curve,=ax.plot(x.index,x[k],S[i],color=C[i],label=label,lw=1.35)
                assert np.array_equal(curve.get_xdata(),x.index.to_numpy())
                assert np.array_equal(curve.get_ydata(),x[k].to_numpy())
            dates.append(dict(run_id=rid,first_zero_R=float(x.index[x.E_res.eq(0)][0]) if x.E_res.eq(0).any() else None,end_R=float(x.E_res.iloc[-1]),first_positive_local_e=float(x.index[x.delta_e>0][0]) if (x.delta_e>0).any() else None))
            if not isC:
                for center in (10,95):
                    w=x.loc[center-2:center+2]
                    for metric in fields:
                        ddy=np.diff(w[metric],n=2); n=np.argmax(abs(ddy)); k=w.index[n+1]
                        perturb.append(dict(figure=name,run_id=rid,window_year=center,field=metric,largest_second_difference=float(ddy[n]),node=float(k),E_res=w.E_res.loc[k],q_R=w.q_R.loc[k],eta=w.eta.loc[k],E_avail=w.E_avail.loc[k],resource_cap_nodes=int((w.ResourceUse_requested>w.ResourceUse).sum()),zero_available_nodes=int(w.E_avail.eq(0).sum())))
            provenance.append(dict(figure=name,input=f'{name}.csv',key=rid,nodes=3201,h=H,transform='identity; Delta_U relative to matching archived control',display='all nodes; path simplification disabled'))
        for ax,k in zip(axs.flat,fields):
            title,unit=labels[k]; ax.set(title=title,ylabel=unit,xlim=(0,100))
            if k.startswith('delta'):ax.axhline(0,color='.5',lw=.65,zorder=0)
            if isC:ax.axvline(dates[0]['first_zero_R'],ls=':',color='.45',lw=.8)
            ax.grid(axis='y',alpha=.16)
        axs[0,0].legend(fontsize=8)
        for ax in axs[-1]:ax.set_xlabel('Time (years)')
        checks[name]=dates
        if isC:
            assert dates[0]['first_zero_R']==58.75 and dates[1]['end_R']>0
            z=f[f.model_version!='V9'].sort_values('t')
            ren=.4*(z.E_res.iloc[0]/25)*(-np.expm1(-z.t/35))
            alpha=1-1/z.eta
            reference=np.minimum(z.Eg_requested,z.E_res/H)
            displaced=np.minimum(ren,reference*alpha)
            np.testing.assert_allclose(z.RenNet,ren,atol=2e-14,rtol=0)
            np.testing.assert_allclose(z.E_g,np.maximum(0,reference-displaced/alpha),atol=2e-14,rtol=0)
            np.testing.assert_allclose(z.Enet,z.E_g*alpha+ren,atol=2e-14,rtol=0)
        save(fig,name if isC else name+'_FINAL')
    pd.DataFrame(trace).to_csv(O/'BOT_SOURCE_TRACE.csv',index=False)
    pd.DataFrame(perturb).to_csv(O/'BOT_TRANSITION_DIAGNOSTICS.csv',index=False)

    fig,axs=plt.subplots(1,2,figsize=(9.2,4.6),layout='constrained')
    x=pd.read_csv(D/'pareto_p0_tau100_world.csv',float_precision='round_trip')
    ptable=[]
    for ax,a,letter,n in zip(axs,ARCH,'AB',(19,13)):
        q=x[x.archetype==a]
        assert q.groupby('policy_id').world_id.nunique().eq(4).all()
        g=q.groupby('policy_id')[['Un','Ue']].mean()
        z=g.to_numpy(); c=z[0]; assert len(z)==221
        left=z[:,None,:]; right=z[None,:,:]
        front=~((right>=left).all(axis=2)&(right>left).any(axis=2)).any(axis=1)
        win=(z>c).all(axis=1)
        assert front.sum()==n and not win.any()
        ax.axvline(c[0],color='.35',ls='--',lw=.8); ax.axhline(c[1],color='.35',ls='--',lw=.8)
        ax.scatter(*z.T,c='.63',s=12,label='All policies')
        ax.scatter(*z[front].T,facecolors='none',edgecolors=C[0],s=33,label='Pareto frontier')
        ax.scatter(*c,marker='D',c=C[1],s=37,label='Baseline p000',zorder=5)
        ax.set(title=f'Configuration {letter} · {n} Pareto-efficient policies',xlabel='$V_n$, index-years',ylabel='$V_e$, index-years')
        ax.legend(loc='best',fontsize=7.5)
        g=g.assign(archetype=a,pareto=front,strict_mean_joint=win).reset_index(); ptable.append(g)
    fig.suptitle('Pareto optimality and joint gains relative to baseline\nP0 · 100-year resource endowment and horizon',fontsize=11)
    pd.concat(ptable).to_csv(O/'PARETO_POLICY_CHECK.csv',index=False)
    checks['pareto']={'policies':[221,221],'front':[19,13],'strict_mean_joint':[0,0]}
    provenance.append(dict(figure='pareto_tau100_rev54',input='pareto_p0_tau100_world.csv',key='archetype,world_id,policy_id',nodes=1768,h=H,transform='four-world average, strict dominance and p000 contrast',display='221 points per package'))
    save(fig,'pareto_tau100_rev54_FINAL')

    summary=pd.read_csv(D/'extraction_full_grid_summary.csv')
    fig,axs=plt.subplots(2,2,figsize=(9.1,6.5),sharex=True,layout='constrained')
    for ax,(a,t) in zip(axs.flat,itertools.product(ARCH,(100,400))):
        for v,ls in [('P0','-'),('B1','--')]:
            times,mean,strict=masks(v,a,t)
            for k,y,col in [('mean',mean,C[0]),('all4',strict,C[1])]:
                n=y.sum(axis=1); r=summary[(summary.arch==a)&(summary.tau==t)&(summary.variant==v)&(summary.criterion==k)].iloc[0]
                assert all(n[round(u/H)]==r[f'y{u}'] for u in (25,50,75,100)) and int(y.any(axis=0).sum())==r.ever
                assert np.array_equal(times,np.arange(3201)*H)
                line,=ax.step(times,n,where='post',ls=ls if k=='mean' else (':' if v=='P0' else '-.'),color=col,lw=1.5,label=f'{v} · '+('scenario mean' if k=='mean' else 'all four scenarios'))
                vertices=line.get_path().vertices
                assert np.array_equal(vertices[::2,0],times) and np.array_equal(vertices[::2,1],n)
                assert np.array_equal(vertices[1::2,0],times[1:]) and np.array_equal(vertices[1::2,1],n[:-1])
                for i,tick in enumerate(times):
                    all_counts.append(dict(variant=v,arch=a,tau=t,criterion=k,t=float(tick),count=int(n[i])))
                for i in np.flatnonzero((n[:-2]==n[2:]) & (n[1:-1]!=n[:-2]))+1:
                    switches=np.flatnonzero(y[i]!=y[i-1])
                    reversals=np.flatnonzero(y[i]!=y[i+1])
                    spikes.append(dict(variant=v,arch=a,tau=t,criterion=k,t=times[i],before=int(n[i-1]),node=int(n[i]),after=int(n[i+1]),entering_or_leaving=';'.join(f'p{j:03}' for j in switches),next_changes=';'.join(f'p{j:03}' for j in reversals)))
        ax.set(title=('Market configuration (A)' if a==ARCH[0] else 'Coordinated configuration (B)')+f' · {t}-year endowment',xlabel='Time (years)',ylabel='Number of policies',xlim=(0,100))
        ax.yaxis.set_major_locator(MaxNLocator(integer=True)); ax.grid(axis='y',alpha=.15)
    axs[0,0].legend(fontsize=7.5)
    fig.suptitle('Extraction rule and joint gains in cumulative indices',fontsize=12)
    pd.DataFrame(all_counts).to_csv(O/'P0_B1_ALL_NODE_COUNTS.csv',index=False)
    pd.DataFrame(spikes,columns=['variant','arch','tau','criterion','t','before','node','after','entering_or_leaving','next_changes']).to_csv(O/'P0_B1_SINGLE_NODE_EVENTS.csv',index=False)
    save(fig,'extraction_rule_joint_comparison_FINAL')
    provenance.append(dict(figure='extraction_rule_joint_comparison',input='event_nodes_{P0,B1}_*.npz; extraction_full_grid_summary.csv',key='variant,arch,tau,criterion,time',nodes=3201,h=H,transform='sum of joint flags over policies; checks at 25,50,75,100',display='left grid; steps post'))
    cap=pd.read_csv(D/'extraction_state_and_flow_balance.csv')
    assert set(zip(cap[cap.requested_minus_cap_nodes>0].variant,cap[cap.requested_minus_cap_nodes>0].tau))=={('B1',100)}
    assert sorted(cap[cap.requested_minus_cap_nodes>0].requested_minus_cap_nodes)==[40241,198408]

    guard=pd.read_csv(D/'guard_global_summary.csv').set_index('guard')
    g=json.loads((D/'D2_raw_clip_global_check.json').read_bytes())
    assert guard.observations.eq(45260800).all() and guard.loc['m_max'].active_nodes==g['raw_gt_upper_count']==41651466
    assert (g['P0']['raw_gt_upper_count'],g['P0']['node_count'])==(10371707,11315200)
    public={'cm_cap':'Consumption cap','m_min':'Multiplier floor','Bg_gate_closed':'Budget spending blocked','population_denominator_floor':'Population denominator floor','resource_cap':'Strict fossil withdrawal cap','phosphorus_cap':'Strict phosphorus extraction cap','conflict_boundary':'Conflict boundary','trust_boundary':'Trust boundary','governability_boundary':'Governability boundary','eta_floor':'Efficiency floor','energy_available_zero':'Zero available energy','private_residual_floor':'Nonpositive private residual rent','rent_share_denominator_floor':'Rent-share denominator floor'}
    fig,(ax,bx)=plt.subplots(2,1,figsize=(8.4,7.3),gridspec_kw={'height_ratios':[1.2,4]},layout='constrained')
    vals=[100*g['strict_fraction'],100*g['P0']['raw_gt_upper_count']/g['P0']['node_count']]
    for i,r in enumerate(vals):ax.text(r-1,i,f'{r:.3f}%',ha='right',va='center',color='white',fontsize=8)
    ax.barh(['All four variants','P0 only'],vals,color=[C[0],C[2]],zorder=0)
    ax.set(title='Strict clipping of the raw multiplier',xlabel='Share of left-endpoint nodes (%)',xlim=(0,100))
    z=guard.drop(index='m_max').sort_values('active_node_fraction')
    vals=100*z.active_node_fraction.to_numpy()
    bx.barh([public[x] for x in z.index],vals,color=C[0],height=.6)
    for i,q in enumerate(vals):bx.text(q+.008,i,(f'{q:.3f}%' if q else '0%'),va='center',fontsize=8)
    bx.set(title='Other 13 diagnostic indicators · all four variants',xlabel='Share of 45,260,800 left-endpoint nodes per indicator (%)',xlim=(0,.68))
    fig.suptitle('Frequency of clipping and diagnostic conditions',fontsize=12)
    save(fig,'guard_frequency_all14_FINAL')
    checks['m_clip']=g
    provenance.append(dict(figure='guard_frequency_all14',input='guard_global_summary.csv; D2_raw_clip_global_check.json',key='guard',nodes=45260800,h=H,transform='strict D2 raw clip separately from 13 K2 predicates',display='separate scales; nine zero K2 predicates'))
    pd.DataFrame(provenance).to_csv(O/'PLOT_DATA_PROVENANCE.csv',index=False)
    (O/'NUMERIC_FIGURE_CHECKS.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf8')
if __name__=='__main__':plots()



