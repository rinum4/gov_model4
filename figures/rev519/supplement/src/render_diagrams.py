from pathlib import Path
import json,subprocess,os,shutil
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from matplotlib.patches import Rectangle,Polygon,FancyArrowPatch,Circle
O=Path(__file__).resolve().parents[1]
D=O.parents[2]/'visual/data'
SRC=Path(__file__).parent
edges=[]; loops=[]
def emit_graph(name,title,nodes,links,notes,rank='LR'):
    dot=['digraph diagram {',f'graph [rankdir={rank},splines=polyline, nodesep=.32, ranksep=.55, pad=.22, bgcolor=white, fontname="DejaVu Sans", fontsize=13, labelloc=t, label={json.dumps(title,ensure_ascii=False)}];',
      'node [shape=box, style="rounded,filled", fillcolor="#f3f7fa", color="#678194", fontname="DejaVu Sans",fontsize=10, margin=".14,.10"];',
      'edge [color="#3b5265", fontcolor="#172d40",fontname="DejaVu Sans", fontsize=10, arrowsize=.70];']
    fixed = name.startswith('CLD')
    positions={
        'R':(65,405),'q':(185,405),'req':(313,405),'draw':(445,405),'gross':(572,405),
        'eta':(185,320),'net':(572,320),'avail':(572,245),'ya':(572,154),'y':(572,63),
        'w':(742,63),'budget':(742,154),'sec':(742,245),'dec':(742,320),'c':(655,200),
        'rent':(445,63),'ip':(313,63),'A':(185,63),'X':(185,168),'u':(285,252),'m':(449,252),'load':(110,252),'am':(65,63),
        't':(341,191),'g':(338,116),'yr':(445,150),'note':(407,-11)}
    for k,label in nodes.items():dot.append(f'{k} [label={json.dumps(label,ensure_ascii=False)}'+(f',pos="{positions[k][0]},{positions[k][1]}!"' if fixed else '')+'];')
    for k,(src,dst,sg,formula,ref,branch,delay) in enumerate(links,1):
        status=sg in ('+','-')
        text=('−' if sg=='-' else '+' if sg=='+' else '') if name.startswith('CLD') else ''
        attrs=f'label="{text + chr(185) if fixed and (src,dst)==('u','m') else text}"'
        if (name.startswith('CLD') and not status):attrs+=',style=dashed'
        if delay:attrs+=',penwidth=1.55'
        if fixed and (src,dst)==('draw','R'):attrs+=',pos="e,65,425 445,425 445,470 65,470 65,426",lp="255,464"'
        dot.append(f'{src} -> {dst} [{attrs}];')
        edges.append(dict(figure=name,edge_id=f'{name}:{k}',source=nodes[src].replace('\n',' '),target=nodes[dst].replace('\n',' '),polarity=('conditional' if status and branch else sg),active_branch_sign=sg if status else '',formula=formula,source_ref=ref,working_region=branch or 'argument varied independently',clip_or_gate=branch or 'none on shown link',delay='stock integration' if delay else 'algebraic'))
    dot.append(f'caption [shape=plaintext,fontsize=9,label={json.dumps(notes,ensure_ascii=False)}'+(',pos="407,-12!"' if fixed else '')+'];')
    dot.append('}')
    text='\n'.join(dot)+'\n'
    name = {'SFD_V9_KERNEL_RECONSTRUCTED_OVERVIEW':'S04_EN','V91_DISPLACEMENT_OVERLAY':'S05_EN'}[name]
    dotfile=O/'src'/f'{name}.dot'
    dotfile.write_text(text,encoding='utf8')
    exe=shutil.which('neato' if fixed else 'dot')
    if exe is None: raise RuntimeError('Graphviz dot required')
    if fixed: (O/'figures/pdf').mkdir(exist_ok=True)
    for f in (('svg','png','pdf') if fixed else ('svg','png')):
        cmd=[exe,f'-T{f}',str(dotfile),'-o',str(O/f/f'{name}.{f}')]
        if fixed:cmd.insert(1,'-n2')
        if f=='png':cmd.insert(1,'-Gdpi=320')
        subprocess.run(cmd,check=True)
        if f=='png':
            out=O/'png'/f'{name}.png'
            with Image.open(out) as im: image=im.copy()
            image.save(out,dpi=(320,320))
def f(a,b,s,formula,src,branch='',delay=False):return (a,b,s,formula,src,branch,delay)

def overview():
    n=dict(Y='Total output',r='Private rent',p='Private investment',A='Private capital stocks\nA, H, Q',pi='Taxes and public rent',Bg='Budget balance',g='Public investment',Ap='Public capital',n='Instantaneous\npopulation score',e='Instantaneous\ncapital-owner score',Un='Population index\nintegrator',Ue='Capital-owner index\nintegrator')
    l=[f('Y','r','+','Rent=max(0,αY share−cost)','kernel 364–368','interior rent'),f('r','p','+','Ip=θp max(0,Rent(1−taxK−γpriv))','kernel 369–385','positive residual; positive net share'),f('p','A','+','0.8, 0.1, 0.1 of Ip; capital laws subtract own depreciation','kernel 384–387,513–519','not projected lower',True),f('Y','pi','+','TaxW+TaxK+Rent_pop','kernel 367–374','hold shares and costs fixed; any active tax'),f('pi','Bg','+','Bg adds revenues net of expenditure','kernel 521–529,574','before projection',True),f('Bg','g','+','Ig=s_g max(Bg,0)','kernel 375–376','Bg>0 and s_g>0'),f('g','Ap','+','A_pub next += h[Ig−A_pub/τA]','kernel 514,571','before projection',True),f('r','e','+','elite flow through Rent_net/[(PK+eps) y_e0]','kernel 388,395–413','hold other terms fixed and positive residual shares'),f('Y','n','conditional','Y→wagePool_net→cm→welfare flow','kernel 372–374,390–411','fixed α, other income, other score terms; positive until consumption cap'),f('n','Un','+','U_n next=U_n+h w_n','kernel 567,585','h>0',True),f('e','Ue','+','U_e next=U_e+h w_e','kernel 566,584','h>0',True)]
    emit_graph('SFD_V9_KERNEL_RECONSTRUCTED_OVERVIEW','Stocks and scoring relationships',n,l,'Private investment is allocated 80:10:10.\nHeavy arrows show contributions to changes in\nstocks or cumulative indices. Other links carry information.',rank='TB')

def overlay():
    n=dict(req='Original gross extraction request',cap='Gross extraction before displacement\nmin(request, remaining stock / (step × coefficient))',eta='Net energy fraction\n1 − 1 / η',ref='Net fossil energy\nbefore displacement',ren='External net energy\n0.4 × reference extraction × (1 − exp(−t/35))',sub='Displaced net energy\nmin(external, fossil)',eg='Actual gross extraction\nbaseline − (displaced energy / net energy fraction)\nfloored at zero',use='Fossil stock withdrawal',net='Total net energy\nnet fossil + external energy',avail='Available energy\nafter operating energy costs')
    l=[f('req','cap','+','Eg0=min(Eg_req,R/(h k))','canonical adapter 20–25','request-limited branch'),f('cap','ref','+','F0=Eg0(1−1/η)','overlay 19–22','η>1'),f('eta','ref','+','F0=Eg0(1−1/η)','overlay 19–22','Eg0>0'),f('ref','sub','+','D=min(RenNet,F0)','overlay 22','F0<RenNet, DISPLACEMENT'),f('ren','sub','+','D=min(RenNet,F0)','overlay 22','RenNet<F0, DISPLACEMENT'),f('sub','eg','-','Eg=max(0,Eg0−D/(1−1/η))','overlay 23','positive Eg before floor; η>1'),f('cap','eg','+','Eg=max(0,Eg0−D/(1−1/η))','overlay 23','fixed D and η; positive before floor'),f('eg','use','+','Use=k Eg','overlay 24','k>0; original capped draw retained when D=0'),f('eg','net','+','Enet=Eg f+RenNet','overlay 25–26','f>0'),f('eta','net','+','Enet=Eg f+RenNet','overlay 25–26','fixed Eg>0'),f('ren','net','+','Enet=Eg f+RenNet','overlay 25–26','direct link holding Eg fixed; net slope 0 before full displacement'),f('net','avail','+','Eavail=max(0,Enet−Etech)','overlay 26–27; kernel aux 318','Enet>Etech')]
    emit_graph('V91_DISPLACEMENT_OVERLAY','Energy displacement in V9.1',n,l,'The model budget does not finance the external energy flow.\nSee the link registry for branch conditions.',rank='TB')

def stock():
    fields=[
      ('A','Private capital','0.8 × private investment','Depreciation', '0.8 I_p', 'A/τ_A'),
      ('H','H stock','0.1 × private investment','Depreciation', '0.1 I_p', 'H/τ_H'),
      ('Q','Q stock','0.1 × private investment','Depreciation', '0.1 I_p', 'Q/τ_Q'),
      ('A_pop','Public capital','Public investment','Depreciation', 'I_g', 'A_pub/τ_A'),
      ('Bg','Budget balance','Taxes + public rent','Transfers, services,\nsecurity, investment','TaxK+TaxW+Rent_pop','1[Bg>0](TU+SVC+SEC+I_g)'),
      ('R','Fossil resource stock','','Withdrawal','', 'min(k_gross Eg_req,R/h)'),
      ('Ph','Phosphorus stock','','Extraction','','min(Pext_requested,Ph/h)'),
      ('P','Population','Births','Deaths','Birth=b_cm P','Deaths=d P'),
      ('Fs','Soil fertility','Recovery¹','Use','r_soil(1−Fs)','d_soil Fprod'),
      ('L_arb','Arable land','','Loss','','0.002 L_arb'),
      ('L_sol','Land for solar\nenergy','Expansion under shortage','Retirement','γ_sol max(0,Eneed−Enet)','L_sol/τ_sol'),
      ('C','Conflict','Escalation²','Decline²','r_C( b1 Gap+b2 fc12/(food_pc_norm+fc12)+b3 Ineq_eff)(1−C) 1[C<1]','d_C C(1+μ_sec SEC_core) 1[C>0]'),
      ('T','Trust','Recovery²','Decline²','r_T(Tmax−T) 1[T<1]','d_T[a1 Gap+a2 Ineq_eff+a3 Ceff+a4 fc12/(food_pc_norm+fc12)+a5(1−Geff)+a6 CollapseRisk] 1[T>0]'),
      ('G','Governability','Recovery²','Decline²','r_G(Gmax−G) 1[G<1]','d_G Lctrl/(1+Teff) 1[G>0]'),
      ('U_pop','Population index\nintegrator','Score flow³','','w_n',''),
      ('U_elit','Capital-owner index\nintegrator','Score flow³','','w_e','')]
    st=pd.read_csv(D/'states.csv').set_index('code')
    assert set(st.index)=={e[0] for e in fields} and len(st)==16
    names={'A_pop':'A_{pub}','Bg':'B_g','R':'E_{res}','Ph':'R_{Ph}','Fs':'F_s','L_arb':'L_{arb}','L_sol':'L_{sol}','U_pop':'U_n','U_elit':'U_e'}
    diagram='S03_EN'
    led=[]
    plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none','svg.hashsalt':'SDR54'})
    fig,axs=plt.subplots(1,2,figsize=(12.6,8.0))
    fig.subplots_adjust(left=.025,right=.975,top=.855,bottom=.15,wspace=.09)
    fig.suptitle('Stocks, flows and integrators in the baseline model',fontsize=17,y=.975)
    fig.text(.5,.922,'Rectangle: stock or integrator · Valve: rate term · Cloud: external boundary · Dotted arrow: information link',ha='center',fontsize=9)
    for i,(code,name,linr,rout,fin,fout) in enumerate(fields):
        ax=axs[i//8]; y=7.6-i%8; lo=3.73; hi=6.97
        ax.set(xlim=(0,11),ylim=(0,8.2)); ax.axis('off')
        ax.add_patch(Rectangle((lo,y-.24),hi-lo,.48,fc='#e7f0f7',ec='#28536c',lw=1.15))
        sym=names.get(code,code)
        ax.text((lo+hi)/2,y+.035,f'${sym}$  {name}',ha='center',va='center',fontsize=7.9)
        for side,label,formula in [('in',linr,fin),('out',rout,fout)]:
            if not label:continue
            signed=code.startswith('U_') or code in ('C','T','G','Fs')
            x0,x1=(.55,lo) if side=='in' else (hi,10.45)
            x=(x0+x1)/2
            c='#546b7b'
            if signed:
                ax.annotate('',xy=(x1,y),xytext=(x0,y),arrowprops=dict(arrowstyle='->',lw=1,linestyle='--',color=c))
            else:
                for d in (-.044,.044):ax.plot([x0,x1],[y+d,y+d],color=c,lw=.8)
                ax.annotate('',xy=(x1,y),xytext=(x1-.45,y),arrowprops=dict(arrowstyle='-|>',lw=.8,color=c))
            r=.085
            ax.add_patch(Polygon([(x-r,y-r),(x+r,y+r),(x+r,y-r),(x-r,y+r)],closed=True,fc='white',ec=c,lw=.8))
            if not signed:
                xx=x0 if side=='in' else x1
                for dx,dy in [(-.11,.03),(0,.07),(.1,.025),(-.03,-.035)]:
                    ax.add_patch(Circle((xx+dx,y+dy),.115,fc='white',ec=c,lw=.55))
            ax.text(x,y+.14,label,ha='center',va='bottom',fontsize=7.4)
            row=st.loc[code]
            sig='conditional' if signed else '+' if side=='in' else '-'
            edges.append(dict(figure=diagram,edge_id=f'{diagram}:{code}:{side}',source=label.replace('\n',' ') if side=='in' else sym,target=sym if side=='in' else label.replace('\n',' '),polarity=sig,active_branch_sign='+' if side=='in' else '-',formula=formula,source_ref=f"kernel RegimeModel.step:{row.equation_line},{row.update_line}; adapter canonical for R/Ph",working_region='signed state-rate component' if signed else 'stock step, away from projection',clip_or_gate=row.bound,delay='stock integration'))
        row=st.loc[code]
        if code in ('A','Bg'):
            vx=(hi+10.45)/2
            ax.annotate('',xy=(vx,y-.10),xytext=(hi-.13,y-.23),arrowprops=dict(arrowstyle='->',connectionstyle='arc3,rad=.25',lw=.82,linestyle=':',color='#5a5250'))
            edges.append(dict(figure=diagram,edge_id=f'{diagram}:{code}:info',source=names.get(code,code),target=rout.replace('\n',' '),polarity='conditional' if code=='Bg' else '+',active_branch_sign='+',formula='1[Bg>0] (TU+SVC+SEC+Ig)' if code=='Bg' else 'A/τ_A',source_ref='kernel step 521–528 and aux 375–379' if code=='Bg' else 'kernel step 513',working_region='Bg>0; positive total budget share' if code=='Bg' else 'τ_A>0',clip_or_gate='Bg>0' if code=='Bg' else 'none',delay='algebraic information link'))
        led.append(dict(state=code,symbol=sym,title=name.replace('\n',' '),units=row.units,derivative=row.rate,inflow=fin,outflow=fout,initial=row.initial,bound=row.bound,equation_line=row.equation_line,state_update_line=row.update_line,function='RegimeModel.step; canonical substitutions for R and Ph'))
    fig.text(.26,.875,'Capital, budget, resources and population',ha='center',fontsize=11)
    fig.text(.74,.875,'Land, institutions and cumulative indices',ha='center',fontsize=11)
    fig.text(.04,.096,'¹ The sign of the soil recovery term is the sign of (1 − soil fertility).',fontsize=8)
    fig.text(.04,.068,'² Dashed arrows represent signed rate terms. Branches activate under the conditions in the model code.',fontsize=8)
    fig.text(.04,.040,'³ The integrator accumulates a signed score. See Supplement A and the registry for equations, thresholds and financial links.',fontsize=8)
    fig.savefig(O/'svg'/f'{diagram}.svg',metadata={'Date':None})
    fig.savefig(O/'png'/f'{diagram}.png',dpi=320)
    plt.close(fig)
    pd.DataFrame(led).to_csv(O/'STOCK_FLOW_LEDGER.csv',index=False)
if __name__ == '__main__':
    overview(); stock(); overlay()
    pd.DataFrame(edges).to_csv(O/'EDGE_LEDGER.csv',index=False)
