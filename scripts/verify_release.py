from pathlib import Path
import hashlib,csv,json,sys,subprocess
import pandas as pd
O=Path(__file__).resolve().parents[1]
def run(n,*a,cwd=O):
 subprocess.run([sys.executable,'-B',str(O/n),*a],cwd=cwd,check=True)
if __name__=='__main__':
 verify='--skip-manifest' not in sys.argv
 if verify:
  for row in csv.DictReader((O/'manifest/FILE_INDEX.csv').open(encoding='utf8')):
   p=O/row['path'];assert p.stat().st_size==int(row['bytes'])
   with p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==row['sha256'],p
 a=pd.read_csv(O/'config/archetypes.csv')
 print('Archetypes table:',a.shape)
 assert len(pd.read_csv(O/'model/states.csv'))==16 and len(pd.read_csv(O/'config/worlds.csv'))==4
 run('scripts/generate.py','_replay_d1d2')
 d=O/'_replay_d1d2'
 g=json.loads((d/'D2_raw_clip_global_check.json').read_text())
 assert g['node_count']==45260800 and g['raw_gt_upper_count']==41651466 and g['P0']['raw_gt_upper_count']==10371707
 w=pd.read_csv(d/'winner_sets_by_block.csv')
 assert w['all4'].sum()==33 and w['mean'].sum()==74
 assert len(pd.read_csv(d/'D1_eight_population_nonnegative_winners.csv'))==8
 assert len(pd.read_csv(d/'D1_ten_reclassified_winners.csv'))==10
 assert len(pd.read_csv(O/'data/archival_checks/half_sign_changes.csv'))==3
 print('D1/D2: 33/74; 25/33; 10/74; strict clip 41651466/45260800, P0 10371707/11315200; 3 archived near-boundary changes')
 pair=O/'sources/major_revision/evidence/v9_1_ip02_full_displacement'
 z=pd.read_csv(pair/'IP02_DISPLACEMENT_H.csv');b=pd.read_csv(pair/'IP02_V0_H.csv')
 assert z['index'].is_unique and b['index'].is_unique and len(z)==len(b)==8840
 assert len(z.merge(b,on=['index','arch','tau','world','policy']))==8840
 print('V9.1 matched endpoints:',len(z))
 run('scripts/smoke.py')
 run('visual/figures/src/plots.py')
 print('Fast subset plus plots PASS; full-claim coverage still under review')
