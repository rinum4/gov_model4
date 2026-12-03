from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

O=Path(__file__).resolve().parents[1]
DATA=O.parents[2]/'data/rev519'
plt.rcParams.update({'svg.fonttype':'none','font.size':10,'path.simplify':False})
def read(name):
 return pd.read_csv(DATA/name)

def render():
 a=read('05_POLICY_RESULTS.csv');a=a[a.h.eq(1/32)&a['T'].eq(100)&a.policy.ne('p000')&a['mode'].isin(['OFF','DISPLACEMENT'])];fig,axs=plt.subplots(2,2,figsize=(12,8))
 for i,version in enumerate(['V9/P0','V9.1']):
  for j,arch in enumerate(['CAND_MARKET_LIKE','CAND_COORDINATED_LIKE']):
   ax=axs[i,j];d=a[(a.version==version)&(a.arch==arch)]
   for tau,g in d.groupby('tau'):
    assert len(g)==220 and g.policy.nunique()==220
    ax.scatter(g.mean_d_n,g.mean_d_e,s=7,alpha=.5,label=str(tau))
   ax.axhline(0,color='black',lw=.8);ax.axvline(0,color='black',lw=.8);ax.set_title(version+' / '+('Configuration A' if j==0 else 'Configuration B'));ax.set_xlabel('Mean population index gain (index-years)');ax.set_ylabel('Mean capital-owner index gain (index-years)');ax.grid(alpha=.2)
 axs[0,1].legend(title='Resource endowment (years)',fontsize=8);fig.suptitle('Gains relative to each configuration\'s baseline, mean across four scenarios\nT = 100 years, h = 1/32 year. V9.1 uses unfinanced external energy.');fig.tight_layout(rect=[0,0,1,.92])
 for ext in ('png','svg'):fig.savefig(O/ext/f'S14_EN.{ext}',dpi=220)
 plt.close(fig)

if __name__=='__main__':
 render()
