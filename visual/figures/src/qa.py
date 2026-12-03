from pathlib import Path
import itertools,re,json,xml.etree.ElementTree as ET
import numpy as np,pandas as pd
from PIL import Image,ImageOps,ImageDraw
O=Path(__file__).resolve().parents[2]
SVG=O/'figures/svg'; PNG=O/'figures/png'; QA=O/'qa'
QA.mkdir(exist_ok=True)
def segments(d):
    coords=np.array(re.findall(r'-?\d+(?:\.\d+)?',d),dtype=float).reshape(-1,2)
    if len(coords)<4:return coords
    diff=np.linspace(0,1,13)[:,None]
    result=[coords[0:1]]
    for j in range(0,len(coords)-1,3):
        a,b,c,e=coords[j:j+4]
        result.append((1-diff)**3*a+3*(1-diff)**2*diff*b+3*(1-diff)*diff**2*c+diff**3*e)
    return np.vstack(result)
def crossing(a,b):
    aa,ab=a[:-1,None],a[1:,None]
    ba,bb=b[None,:-1],b[None,1:]
    def cross(x,y):return x[...,0]*y[...,1]-x[...,1]*y[...,0]
    return bool(((cross(ab-aa,ba-aa)*cross(ab-aa,bb-aa)<-1e-7)&(cross(bb-ba,aa-ba)*cross(bb-ba,ab-ba)<-1e-7)).any())
def overlaps(svg):
    ns={'s':'http://www.w3.org/2000/svg'}
    root=ET.parse(svg)
    boxes={}
    edges=[]
    for g in root.findall('.//s:g',ns):
        kind=g.get('class')
        if kind=='node':
            name=g.findtext('s:title',namespaces=ns)
            paths=g.findall('s:path',ns)+g.findall('s:polygon',ns)
            xy=np.vstack([np.array(re.findall(r'-?\d+(?:\.\d+)?',p.get('d',p.get('points',''))),dtype=float).reshape(-1,2) for p in paths]) if paths else None
            if xy is not None:
                boxes[name]=np.r_[xy.min(axis=0),xy.max(axis=0)]
        if kind=='edge':
            name=g.findtext('s:title',namespaces=ns)
            p=g.find('s:path',ns)
            if p is not None:edges.append((name,segments(p.attrib['d'])))
    intersect=[]
    for (n,a),(m,b) in itertools.combinations(edges,2):
        if not (set(n.split('->'))&set(m.split('->'))) and crossing(a,b):intersect.append([n,m])
    node=[]
    for (n,a),(m,b) in itertools.combinations(boxes.items(),2):
        if all(np.minimum(a[2:],b[2:])>np.maximum(a[:2],b[:2])):node.append([n,m])
    return dict(edge_crossings=intersect,node_overlap=node)
def run():
    edge=pd.read_csv(O/'EDGE_LEDGER.csv').fillna('')
    loop=pd.read_csv(O/'LOOP_LEDGER.csv')
    assert edge.edge_id.is_unique and not edge.source_ref.eq('').any()
    assert len(pd.read_csv(O/'STOCK_FLOW_LEDGER.csv'))==16
    for l in loop.itertuples():
        ss=edge.set_index('edge_id').loc[l.edges.split(';')]
        assert all(a==b for a,b in zip(ss.target,np.roll(ss.source,-1)))
        signs=ss.active_branch_sign.tolist()
        assert all(x in ('+','-') for x in signs)
        assert l.product==('-' if signs.count('-')%2 else '+')
    records=[]; sheets=[]
    rendered=['CLD_V9_KERNEL_RECONSTRUCTED_FINAL','SFD_V9_KERNEL_RECONSTRUCTED_OVERVIEW','V91_DISPLACEMENT_OVERLAY']
    for name in rendered:
        outcome=overlaps(SVG/f'{name}.svg')
        assert not outcome['node_overlap'],(name,outcome)
        if name.startswith('CLD'):assert not outcome['edge_crossings'],(name,outcome)
        sheets.append(dict(figure=name,**outcome))
    report=[]
    for j,p in enumerate(sorted(PNG.glob('*.png'))):
        img=Image.open(p).convert('RGB')
        with Image.open(p) as asset: density=asset.info.get('dpi')
        assert density and abs(density[0]-320)<1
        xml=(SVG/f'{p.stem}.svg').read_text(encoding='utf8')
        assert '<text' in xml
        assert not re.search(r'±\*|Bg_plus|p\.thta|до хука|_down',xml)
        report.append(dict(figure=p.stem,width_px=img.width,height_px=img.height,dpi=round(density[0]),svg_editable_text=True))
        gray=ImageOps.grayscale(img).convert('RGB')
        for label,x,dest in [('full',img,(1150,850)),('column_gray',gray,(340,420))]:
            x.thumbnail(dest)
            x.save(QA/f'{j:02}_{label}.png')
    for label in ('full','column_gray'):
        aset=sorted(QA.glob(f'any_{label}'))
        aset=sorted(x for x in QA.glob(f'*_{label}.png') if x.name[:2].isdigit())
        a=(400,365) if label=='full' else (365,435)
        sheet=Image.new('RGB',(a[0]*3,a[1]*((len(aset)+2)//3)),'#eee')
        for i,(p,meta) in enumerate(zip(aset,report)):
            x=Image.open(p); x.thumbnail((a[0]-10,a[1]-33)); y=(i//3)*a[1]; h=(i%3)*a[0]
            sheet.paste(x,(h+(a[0]-x.width)//2,y))
            ImageDraw.Draw(sheet).text((h+8,y+a[1]-25),meta['figure'],fill='black')
        sheet.save(QA/f'contact_{label}.png')
    pd.DataFrame(report).to_csv(O/'FIGURE_RENDER_MANIFEST.csv',index=False)
    (O/'LAYOUT_CHECKS.json').write_text(json.dumps(sheets,ensure_ascii=False,indent=2),encoding='utf8')
if __name__=='__main__':run()
