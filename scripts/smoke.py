from pathlib import Path
import ast,hashlib,inspect,sys,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'sources'))
sys.path.insert(0,str(ROOT/'sources/major_revision/evidence/v9_pf_robustness'))
import run as pf
from major_revision.runner import canonical,mr08_batch
m=json.loads(pf.BASE.read_bytes())
cfg=next(c for c in m['configs'] if c['tau_resource0']==100 and c['theta_private']==c['theta_public']==0)
engine=next(n for n in ast.parse(Path(canonical.__file__).read_text(encoding='utf8')).body if isinstance(n,ast.FunctionDef) and n.name=='engine')
ds=[n for n in engine.body if isinstance(n,(ast.Assign,ast.AugAssign)) and 'replacements' in ast.unparse(n).split('=',1)[0]]
scope={'SHARES':canonical.SHARES}
exec(compile(ast.Module(body=ds,type_ignores=[]),'<canonical substitutions>','exec'),scope)
source=canonical.model.LEGACY_PATH.read_bytes().decode('utf8')
for old,new in scope['replacements']:source=canonical.model.replace_once(source,old,new)
assert hashlib.sha256(source.encode()).hexdigest()==pf.DIGEST
old='Eg_requested = p.e0 * (KE ** p.phi) * qR'
assert source.count(old)==1
cls=next(n for n in ast.parse(source.replace(old,'Eg_requested = p.e0 * (KE ** p.phi)')).body if isinstance(n,ast.ClassDef) and n.name=='RegimeModel')
node=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='aux');node.returns=None
env=pf.AUX.__globals__.copy()
exec(compile(ast.fix_missing_locations(mr08_batch.ArrayBranches().visit(ast.Module(body=[node],type_ignores=[]))),'<archived B1 substitution>','exec'),env)
q=pf.instance([cfg],.03125)
a=pf.AUX(q)
assert a['qR'][0]==1
assert np.array_equal(a['Eg_requested'],env['aux'](q)['Eg_requested'])
q.s.R*=.5
assert np.allclose(env['aux'](q)['Eg_requested']*pf.AUX(q)['qR'],pf.AUX(q)['Eg_requested'])
for arm in ('P0','P1','P2','B1'):
 q=pf.instance([cfg],.03125);base=pf.AUX(q)
 if arm in ('P1','P2'):
  q.p.Kref=base['A_tot'];q.p.Lref=q.s.P-base['PK'];q.p.Eref=base['Ehouse']
  q.p.be=q.p.alphaA*q.p.EH12/(q.p.Eref+q.p.EH12)
  q.p.Fref=(q.p.Eref/(q.p.Eref+q.p.EH12))**q.p.alphaA
  q.p.bk=q.p.bl=.15;q.p.sigma=1. if arm=='P1' else .5;q.p.demand=False
  a=pf.alternative()(q)
 elif arm=='B1':a=env['aux'](q)
 else:a=base
 np.testing.assert_allclose(a['YA'],base['YA'],rtol=0,atol=1e-12)
 pf.STEP(q,a)
 assert all(np.isfinite(vars(q.s)[k]).all() for k in pf.STATE)
 print(arm,'one left step PASS')
from common import EP
tree=ast.parse((EP/'run.py').read_text(encoding='utf-8-sig'))
k={n.targets[0].id:ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('marker','hook')}
src=inspect.getsource(mr08_batch.kernel);assert src.count(k['marker'])==1
space=dict(vars(mr08_batch));exec(compile(src.replace(k['marker'],k['hook']+k['marker']),'<historical displacement hook>','exec'),space)
_,aux,step=space['kernel']()
q=pf.instance([cfg],.03125);q.displace=np.array([True]);q.xi=np.array([1.]);q.ren=np.array([.001])
z=aux(q);step(q,z)
assert all(np.isfinite(vars(q.s)[k]).all() for k in pf.STATE)
print('V9.1 one left step PASS')
