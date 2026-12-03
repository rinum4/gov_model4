from pathlib import Path
import itertools, json, argparse
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
KEY=['variant','archetype','tau','policy_id']
BLOCKS=list(itertools.product(('P0','P1','P2','B1'),('CAND_MARKET_LIKE','CAND_COORDINATED_LIKE'),(100,400)))
H=.03125
D2='D2_raw_masks_or_reproducible_inputs'
def file(root,folder,b):return root/'data'/folder/('%s_%s_%s.npz'%b)
def table(target,name,rows):
    pd.DataFrame(rows).to_csv(target/name,index=False)

def generate(root,target):
    target.mkdir(parents=True,exist_ok=True)
    strict_world=[]; mean_world=[]; strict_summary=[]; alt=[]; alternatives=[]; inv=[]; counts=[]; d2=[]; boundaries=[]
    for b in BLOCKS:
        bk=dict(zip(KEY,b))
        with np.load(file(root,'D1',b)) as z:
            end=z['end']; initial=z['initial']; s=list(z['states']); ids=z['run_ids'].reshape(4,221)
            sk=z['sK'].reshape(4,221); pop50=z['p50']; U=z['w0'].reshape(4,221,2); pidx=s.index('P')
            P0=initial[pidx].reshape(4,221); PT=end[pidx].reshape(4,221)
            assert np.array_equal(U.reshape(-1,2),end[[s.index('U_pop'),s.index('U_elit')]].T)
            assert np.isfinite(end).all() and (PT[:,0]>0).all()
            d=U-U[:,0:1]
            mean=(d.mean(axis=0)>0).all(axis=1); all4=(d>0).all(axis=(0,2))
            assert np.all(~all4|mean)
            policies=z['policies']
            assert np.array_equal(policies,np.r_[0,np.flatnonzero(mean)])
            p=z['profiles']; names=list(z['profile_fields'])
            assert np.array_equal(p[-1,2:4],U[:,policies].transpose(2,0,1))
            indexes=[names.index(k) for k in ('P','PK','wn','we')]
            q=p[:,indexes]
            assert (q[0,:2]>0).all()
            value=H*(q[:-1,:2]/q[0,:2]*q[:-1,2:]).sum(axis=0)
            dv=value-value[...,0:1]
        counts.append(bk|dict(h=H,policies=221,mean=int(mean.sum()),all4=int(all4.sum()),mean_ids=';'.join(f'p{i:03}' for i in np.flatnonzero(mean)),all4_ids=';'.join(f'p{i:03}' for i in np.flatnonzero(all4))))
        for j,i in enumerate(policies[1:],1):
            k=bk|dict(policy_id=f'p{i:03}')
            rel=PT[:,i]-PT[:,0]
            alt_mean=bool((dv[:,:,j].mean(axis=1)>0).all())
            alt_all4=bool((dv[:,:,j]>0).all())
            direction=';'.join(x for x in ('mean_lost' if not alt_mean else '',('all4_gained' if alt_all4 else 'all4_lost') if alt_all4!=all4[i] else '') if x) or 'unchanged'
            alternatives.append(k|dict(original_mean=True,original_all4=bool(all4[i]),alternative_mean=alt_mean,alternative_all4=alt_all4,direction=direction,changed=direction!='unchanged',min_delta_alt_Un=dv[0,:,j].min(),min_delta_alt_Ue=dv[1,:,j].min(),alt_mean_margin_n=dv[0,:,j].mean(),alt_mean_margin_e=dv[1,:,j].mean()))
            inv.append(k|dict(mean=True,strict=bool(all4[i]),world_count=4))
            if all4[i]:
                strict_summary.append(k|dict(negative_population_world_count=int((rel<0).sum()),min_delta_population=rel.min(),max_delta_population=rel.max(),all_world_nonnegative_population=bool((rel>=0).all()),strict_joint_class=True,world_000=True,world_001=True,world_002=True,world_003=True))
            for w in range(4):
                row=k|dict(world_id=f'world-{w:03}',control_id='p000',h=H,T=100,archive_run_id=ids[w,i],control_run_id=ids[w,0],source_file=file(root,'D1',b).relative_to(root).as_posix(),population_policy_0=P0[w,i],population_control_0=P0[w,0],population_policy_50=pop50[w,i],population_control_50=pop50[w,0],population_policy_T=PT[w,i],population_control_T=PT[w,0],delta_population_T=rel[w],delta_population_T_pct=100*rel[w]/PT[w,0],population_policy_own_change=PT[w,i]-P0[w,i],population_control_own_change=PT[w,0]-P0[w,0],PK_policy_T=sk[w,i]*PT[w,i],PK_control_T=sk[w,0]*PT[w,0],delta_PK_T=sk[w,i]*PT[w,i]-sk[w,0]*PT[w,0],Un_policy_T=U[w,i,0],Un_control_T=U[w,0,0],Ue_policy_T=U[w,i,1],Ue_control_T=U[w,0,1],delta_U_n_T=d[w,i,0],delta_U_e_T=d[w,i,1],positive_n=bool(d[w,i,0]>0),positive_e=bool(d[w,i,1]>0),strict_joint_at_T=bool(all4[i]))
                mean_world.append(row)
                if all4[i]: strict_world.append(row)
                alt.append(k|dict(world_id=f'world-{w:03}',control_id='p000',h=H,T=100,alternative_Un=value[0,w,j],alternative_Ue=value[1,w,j],control_alternative_Un=value[0,w,0],control_alternative_Ue=value[1,w,0],delta_alt_Un=dv[0,w,j],delta_alt_Ue=dv[1,w,j],direction=direction))
        with np.load(file(root,D2,b)) as z:
            m=z['m_raw']; hi=z['m_max']; lo=z['m_min']; used=np.unpackbits(z['postclip_at_upper'],axis=0,count=3200)
        assert m.shape==(3200,4,221) and np.isfinite(m).all()
        assert np.array_equal(np.clip(m,lo,hi)==hi,used)
        gap=m-hi
        scale=np.maximum(np.maximum(abs(m),abs(hi)),1)
        for mult in (.1,1.,10.):
            eps=64*np.finfo('float64').eps*mult
            near=abs(gap)<=eps*scale
            arg=np.unravel_index(np.argmin(abs(gap)),gap.shape)
            boundaries.append(bk|dict(tolerance_multiplier=mult,near_count=int(near.sum()),raw_equal_count=int((gap==0).sum()),raw_below_count=int((gap<0).sum()),lower_clip_count=int((m<lo).sum()),closest_signed_gap=gap[arg],closest_year=arg[0]*H,closest_world=f'world-{arg[1]:03}',closest_policy=f'p{arg[2]:03}'))
        for ph in range(4):
            ds=gap[ph*800:(ph+1)*800]
            mask=used[ph*800:(ph+1)*800]
            for w,i in itertools.product(range(4),range(221)):
                x=ds[:,w,i]; ex=x[x>0]
                d2.append(bk|dict(world_id=f'world-{w:03}',policy_id=f'p{i:03}',phase=ph,phase_start=25*ph,h=H,node_count=800,raw_gt_upper_count=len(ex),raw_equal_upper_count=int((x==0).sum()),postclip_at_upper_count=int(mask[:,w,i].sum()),raw_below_upper_count=int((x<0).sum()),raw_excess_min=ex.min() if len(ex) else None,raw_excess_mean=ex.mean() if len(ex) else None,raw_excess_max=ex.max() if len(ex) else None,m_max=hi[w,i],m_min=lo[w,i],relative_near_tolerance=64*np.finfo('float64').eps))
    for name,rows in [('winner_sets_by_block',counts),('winner_policy_block_inventory',inv),('D1_strict_winners_by_world',strict_world),('D1_strict_winner_population_summary',strict_summary),('D1_mean_winners_by_world',mean_world),('D1_reweighted_policy_classes',alternatives),('D1_alternative_score_by_world',alt),('D1_eight_population_nonnegative_winners',[x for x in strict_summary if x['all_world_nonnegative_population']]),('D1_ten_reclassified_winners',[x for x in alternatives if x['changed']]),('D2_raw_clip_counts_by_block_world_phase',d2),('D2_raw_clip_boundary_cases',boundaries)]:
        table(target,name+'.csv',rows)
    fields=['node_count','raw_gt_upper_count','raw_equal_upper_count','postclip_at_upper_count','raw_below_upper_count']
    a=pd.DataFrame(d2)
    g=a[fields].sum().to_dict(); g['P0']=a[a.variant=='P0'][fields].sum().to_dict()
    g['strict_fraction']=g['raw_gt_upper_count']/g['node_count']
    (target/'D2_raw_clip_global_check.json').write_text(json.dumps(g,indent=2),encoding='utf8')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('output',type=Path)
    args=ap.parse_args()
    generate(ROOT,args.output)
