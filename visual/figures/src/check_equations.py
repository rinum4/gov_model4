from pathlib import Path
import ast,hashlib,json
import pandas as pd
O=Path(__file__).resolve().parents[2]; D=O/'data'
def verify():
    adapter=ast.parse((D/'canonical_adapter_reference.txt').read_text(encoding='utf8'))
    names=lambda n:set(x.id for x in ast.walk(n) if isinstance(x,ast.Name))
    share=next(n for n in adapter.body if isinstance(n,ast.Assign) and 'SHARES' in names(n.targets[0]))
    engine=next(n for n in adapter.body if isinstance(n,ast.FunctionDef) and n.name=='engine')
    ds=[n for n in engine.body if isinstance(n,(ast.Assign,ast.AugAssign)) and 'replacements' in ast.unparse(n).split('=',1)[0]]
    env={}
    exec(compile(ast.Module(body=[share,*ds],type_ignores=[]),'<frozen declarations>','exec'),env)
    src=(D/'legacy_kernel_reference.txt').read_bytes().decode('utf8')
    for old,new in env['replacements']:
        assert src.count(old)==1
        src=src.replace(old,new)
    checksum=hashlib.sha256(src.encode()).hexdigest()
    prov=json.loads((D/'canonical_provenance.json').read_bytes())
    assert checksum==prov['engine_sha256']
    tor=ast.parse(src)
    reg=next(n for n in tor.body if isinstance(n,ast.ClassDef) and n.name=='RegimeModel')
    step=next(n for n in reg.body if isinstance(n,ast.FunctionDef) and n.name=='step')
    state=next(n for n in tor.body if isinstance(n,ast.ClassDef) and n.name=='State')
    components=[n.target.id for n in state.body if isinstance(n,ast.AnnAssign)]
    assert len(components)==16
    stock=pd.read_csv(O/'STOCK_FLOW_LEDGER.csv')
    assert set(stock.state)==set(components)
    initial=json.loads((D/'state_initialization.json').read_bytes())
    examples=[x['initial_state'] for x in initial.values()]
    assert examples and all(set(y)==set(components) for y in examples)
    updates={n.target.attr:n.value for n in step.body if isinstance(n,ast.AugAssign) and isinstance(n.target,ast.Attribute) and ast.unparse(n.target.value)=='s'}
    terms={n.targets[0].id:n.value for n in step.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)}
    bounds={n.targets[0].attr:n.value for n in step.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Attribute) and ast.unparse(n.targets[0].value)=='s'}
    result=[]
    for row in stock.itertuples():
        x=updates[row.state]
        assert isinstance(x,ast.BinOp) and ast.unparse(x.left)=='dt'
        derivative=x.right.id
        code=terms[derivative]
        assert ast.dump(ast.parse(str(row.derivative).strip(),mode='eval').body)==ast.dump(code),row.state
        bound=ast.unparse(bounds[row.state]) if row.state in bounds else 'none'
        assert bound==row.bound,row.state
        if row.state!='R': assert all(y[row.state]==float(row.initial) for y in examples)
        result.append(dict(state=row.state,canonical_derivative=ast.unparse(code),bound=bound,initial_values=';'.join(map(str,sorted({y[row.state] for y in examples}))),representative_runs=len(examples),engine_sha256=checksum,status='PASS'))
    pd.DataFrame(result).to_csv(O/'CANONICAL_STOCK_CHECK.csv',index=False)
if __name__=='__main__':verify()
