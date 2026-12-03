from pathlib import Path
import json,subprocess,os,shutil
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from matplotlib.patches import Rectangle,Polygon,FancyArrowPatch,Circle
O=Path(__file__).resolve().parents[2]; D=O/'data'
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
    dotfile=O/'figures/src'/f'{name}.dot'
    dotfile.write_text(text,encoding='utf8')
    exe=shutil.which('neato' if fixed else 'dot')
    if exe is None: raise RuntimeError('Graphviz dot required')
    if fixed: (O/'figures/pdf').mkdir(exist_ok=True)
    for f in (('svg','png','pdf') if fixed else ('svg','png')):
        cmd=[exe,f'-T{f}',str(dotfile),'-o',str(O/f'figures/{f}'/f'{name}.{f}')]
        if fixed:cmd.insert(1,'-n2')
        if f=='png':cmd.insert(1,'-Gdpi=320')
        subprocess.run(cmd,check=True)
        if f=='png':
            out=O/'figures/png'/f'{name}.png'
            with Image.open(out) as im: image=im.copy()
            image.save(out,dpi=(320,320))
def f(a,b,s,formula,src,branch='',delay=False):return (a,b,s,formula,src,branch,delay)

def cld():
    name='CLD_V9_KERNEL_RECONSTRUCTED_FINAL'
    n=dict(R='Ископаемый\nзапас',q='Качество\nзапаса',req='Валовая\nзаявка',draw='Изъятие\nресурса',gross='Валовая\nдобыча',eta='Эффективность\nпреобразования',net='Чистая энергия',avail='Доступная\nэнергия',ya='Неаграрный\nвыпуск',y='Совокупный\nвыпуск',w='Налог на труд',budget='Бюджетный\nостаток',sec='Безопасность',dec='Снижение\nконфликта',c='Конфликт',rent='Валовая частная\nрента',ip='Частные\nвложения',A='Частный\nкапитал',X='Совокупный\nтехнокапитал X',u='Высвобождение\nтрудовых функций u',m='Множитель m(u)\nс верхним пределом',load='Управленческая\nнагрузка',am='Амортизация',t='Доверие',g='Управляемость',yr='Аграрный\nвыпуск')
    l=[
      f('R','q','+','q=qmin+(1−qmin)(R/R0)^γ','kernel aux 298–299','R>0, γ>0, qmin<1'),
      f('q','req','+','Eg_req=e0 KE^φ q','canonical adapter 20–26','e0 KE^φ>0'),
      f('req','draw','+','Use=min(k Eg_req,R/h)','canonical adapter 20–26','k Eg_req<R/h, k>0'),
      f('draw','R','-','R_next=max(0,R−h Use)','canonical adapter 33; kernel step 582,598','R−h Use>0',True),
      f('draw','gross','+','Eg=Use/k','canonical adapter 25','k>0'),
      f('q','eta','+','η=max(1+1e−6,ηmin+(η0−ηmin)q^β(1+sη Eff_gain))','kernel aux 300–306','raw above floor; β>0, η0>ηmin, q>0'),
      f('eta','net','+','Eg(1−1/η)','canonical adapter 26','Eg>0, η>1'),
      f('gross','net','+','Eg(1−1/η)','canonical adapter 26','η>1'),
      f('net','avail','+','max(0,Enet−Etech)','kernel aux 311–318','Enet>Etech'),
      f('avail','ya','+','YA∝[s_house Eavail/(s_house Eavail+EH12)]^α_A','kernel aux 319–321,355','positive energy share and interior denominator; m,C fixed'),
      f('ya','y','+','Y=YA+YR','kernel aux 357'),
      f('y','w','+','TaxW=taxW·(1−α)Y','kernel aux 371–373','taxW>0, α<1, α fixed'),
      f('w','budget','+','Bg_next=max(0,Bg+h[TaxW+…−expenses])','kernel step 521–529,574,590','before lower projection',True),
      f('budget','sec','+','SEC=θ_sec max(Bg,0)','kernel aux 375–379','Bg>0, θ_sec>0'),
      f('sec','dec','+','dC_down=dC·C(1+μ_sec SEC/(SEC+SEC12))','kernel aux 404; step 535–537','C>0, μ_sec>0, SEC12>0'),
      f('dec','c','-','C_next=max(0,C+h[dC_up−dC_down])','kernel step 532–538,575,601','before lower projection',True),
      f('c','ya','-','YA∝1/(1+κ_C clip(C,0,1))','kernel aux 271,355','0<C<1, numerator positive'),
      f('y','rent','+','Rent=max(0,αY k_priv−costs)','kernel aux 364–368','positive raw rent, α k_priv>0, costs fixed'),
      f('rent','ip','+','Ip=θp max(0,Rent−TaxK−Divpriv); TaxK and Divpriv proportional','kernel aux 369–384','raw balance positive, θp>0 and 1−taxK−γpriv>0'),
      f('ip','A','+','A_next=max(0,A+h[0.8Ip−A/τA])','kernel aux 385; step 513,570,588','not projected lower',True),
      f('A','X','+','X=A+A_pub','kernel aux 276'),
      f('A','am','+','Dep=A/τ_A','kernel step 513','τ_A>0'),
      f('t','yr','+','YR∝f_stab; f_stab contains increasing trust factor','kernel aux 273,350–356','0<T<1 and other factors positive'),
      f('g','yr','+','YR∝f_stab; f_stab contains increasing governability factor','kernel aux 272,350–356','0<G<1 and other factors positive'),
      f('yr','y','+','Y=YA+YR','kernel aux 357'),
      f('am','A','-','A_next=max(0,A+h[0.8Ip−Dep])','kernel step 513,570,588','before projection',True),
      f('X','u','+','PW=s0W P exp(−kA X−kH H); u=max(0,P−PK−PW−PA)/Peff','kernel aux 276,289–295','kA PW>0; P,H,Q fixed; raw released labor >0'),
      f('u','m','+','m=clip(m0+muU*u,mmin,mmax)','kernel aux 343','muU>0; strict interior; derivative zero on strictly clipped branches'),
      f('m','ya','+','YA=yyA*m*[Ehouse/(Ehouse+EH12)]^alpha_A/(1+kappaC*Ceff)','kernel aux 355','positive available energy and numerator coefficient; fixed energy and conflict'),
      f('u','load','+','Lctrl=L0+l1*Gap+l2*Ineq_eff+l3*u+l4*m','kernel aux 401','l3>0 for the direct partial derivative with m and other arguments fixed; persists under clip')]

    for label,kind,idx,reason in [
        ('B1','B',[1,2,3,4],'Качество и заявка: только на ветви, где лимит остатка не активен.'),
        ('R1','R',[12,13,14,15,16,17,11],'Бюджет и безопасность: расходы и конфликт реагируют внутри допустимой области.'),
        ('B2','B',[22,26],'Амортизация: при положительном сроке выбытия и вне проекции.'),
        ('R2','R',[18,19,20,21,27,28,29,11],'Автоматизация и частное накопление: только при внутренней ветви m, положительной ренте и активном инвестировании.')]:
        signs=[l[i-1][2] for i in idx]
        assert np.prod([1 if s=='+' else -1 for s in signs])==(1 if kind=='R' else -1)
        assert all(l[a-1][1]==l[b-1][0] for a,b in zip(idx,idx[1:]+idx[:1]))
        loops.append(dict(figure=name,loop=label,path=' → '.join(n[l[i-1][0]].replace('\n',' ') for i in idx+[idx[0]]),edges=';'.join(f'{name}:{i}' for i in idx),signs=' '.join(signs),product='+' if kind=='R' else '-',activation=reason,delay='включает интегрируемый запас',interpretation='local structural route; no dominance claim'))
    emit_graph(name,'Причинные контуры базовой модели',n,l,'Знаки действуют внутри указанных ветвей.\nЖирные стрелки → изменение запаса на следующем шаге.\nB1 · изъятие; R1 · бюджет и безопасность; B2 · амортизация; R2 · автоматизация и накопление.\n¹ Внутри пределов связь u → m положительна; при строгом отсечении ∂m/∂u = 0.',rank='TB')

def overview():
    n=dict(Y='Совокупный выпуск',r='Частная рента',p='Частные вложения',A='Частные фонды\nA · H · Q',pi='Налоги и публичная рента',Bg='Бюджетный остаток',g='Публичные вложения',Ap='Публичный фонд',n='Текущая оценка\nнаселения',e='Текущая оценка\nвладельцев',Un='Интегратор\nоценки населения',Ue='Интегратор\nоценки владельцев')
    l=[f('Y','r','+','Rent=max(0,αY share−cost)','kernel 364–368','interior rent'),f('r','p','+','Ip=θp max(0,Rent(1−taxK−γpriv))','kernel 369–385','positive residual; positive net share'),f('p','A','+','0.8, 0.1, 0.1 of Ip; capital laws subtract own depreciation','kernel 384–387,513–519','not projected lower',True),f('Y','pi','+','TaxW+TaxK+Rent_pop','kernel 367–374','hold shares and costs fixed; any active tax'),f('pi','Bg','+','Bg adds revenues net of expenditure','kernel 521–529,574','before projection',True),f('Bg','g','+','Ig=s_g max(Bg,0)','kernel 375–376','Bg>0 and s_g>0'),f('g','Ap','+','A_pub next += h[Ig−A_pub/τA]','kernel 514,571','before projection',True),f('r','e','+','elite flow through Rent_net/[(PK+eps) y_e0]','kernel 388,395–413','hold other terms fixed and positive residual shares'),f('Y','n','conditional','Y→wagePool_net→cm→welfare flow','kernel 372–374,390–411','fixed α, other income, other score terms; positive until consumption cap'),f('n','Un','+','U_n next=U_n+h w_n','kernel 567,585','h>0',True),f('e','Ue','+','U_e next=U_e+h w_e','kernel 566,584','h>0',True)]
    emit_graph('SFD_V9_KERNEL_RECONSTRUCTED_OVERVIEW','Архитектура запасов и оценочных зависимостей',n,l,'Частные вложения распределяются 80 : 10 : 10.\nЖирные стрелки обозначают вклад в изменение запасов\nили накопленных индексов. Остальные связи информационные.',rank='TB')

def overlay():
    n=dict(req='Исходная валовая заявка',cap='Валовая добыча до замещения\nминимум: заявка или остаток / (шаг × коэффициент)',eta='Коэффициент чистой отдачи\n1 − 1 / η',ref='Чистый ископаемый поток\nдо замещения',ren='Внешняя чистая энергия\n0,4 × опорная добыча × (1 − exp(−t/35))',sub='Вытесненный чистый поток\nминимум внешнего и ископаемого',eg='Фактическая валовая добыча\nисходная − (вытеснение ÷ чистая отдача)\nс нижним пределом 0',use='Изъятие ископаемого запаса',net='Суммарная чистая энергия\nчистая ископаемая + внешняя',avail='Доступная энергия\nостаток после издержек эксплуатации')
    l=[f('req','cap','+','Eg0=min(Eg_req,R/(h k))','canonical adapter 20–25','request-limited branch'),f('cap','ref','+','F0=Eg0(1−1/η)','overlay 19–22','η>1'),f('eta','ref','+','F0=Eg0(1−1/η)','overlay 19–22','Eg0>0'),f('ref','sub','+','D=min(RenNet,F0)','overlay 22','F0<RenNet, DISPLACEMENT'),f('ren','sub','+','D=min(RenNet,F0)','overlay 22','RenNet<F0, DISPLACEMENT'),f('sub','eg','-','Eg=max(0,Eg0−D/(1−1/η))','overlay 23','positive Eg before floor; η>1'),f('cap','eg','+','Eg=max(0,Eg0−D/(1−1/η))','overlay 23','fixed D and η; positive before floor'),f('eg','use','+','Use=k Eg','overlay 24','k>0; original capped draw retained when D=0'),f('eg','net','+','Enet=Eg f+RenNet','overlay 25–26','f>0'),f('eta','net','+','Enet=Eg f+RenNet','overlay 25–26','fixed Eg>0'),f('ren','net','+','Enet=Eg f+RenNet','overlay 25–26','direct link holding Eg fixed; net slope 0 before full displacement'),f('net','avail','+','Eavail=max(0,Enet−Etech)','overlay 26–27; kernel aux 318','Enet>Etech')]
    emit_graph('V91_DISPLACEMENT_OVERLAY','Вычислительный механизм энергетического замещения V9.1',n,l,'Внешний поток не финансируется модельным бюджетом.\nВсе условия ветвей даны в реестре связей.',rank='TB')

def stock():
    fields=[
      ('A','Частный капитал','0,8 частных вложений','Амортизация', '0.8 I_p', 'A/τ_A'),
      ('H','Фонд H','0,1 частных вложений','Амортизация', '0.1 I_p', 'H/τ_H'),
      ('Q','Фонд Q','0,1 частных вложений','Амортизация', '0.1 I_p', 'Q/τ_Q'),
      ('A_pop','Публичный капитал','Публичные вложения','Амортизация', 'I_g', 'A_pub/τ_A'),
      ('Bg','Бюджетный остаток','Налоги + публичная рента','Трансферты, услуги,\nбезопасность, вложения','TaxK+TaxW+Rent_pop','1[Bg>0](TU+SVC+SEC+I_g)'),
      ('R','Ископаемый запас','','Изъятие','', 'min(k_gross Eg_req,R/h)'),
      ('Ph','Запас фосфора','','Извлечение','','min(Pext_requested,Ph/h)'),
      ('P','Население','Рождения','Смерти','Birth=b_cm P','Deaths=d P'),
      ('Fs','Плодородие','Восстановление¹','Использование','r_soil(1−Fs)','d_soil Fprod'),
      ('L_arb','Пашня','','Сокращение','','0.002 L_arb'),
      ('L_sol','Земля солнечной\nэнергетики','Прирост при дефиците','Выбытие','γ_sol max(0,Eneed−Enet)','L_sol/τ_sol'),
      ('C','Конфликт','Нарастание²','Снижение²','r_C( b1 Gap+b2 fc12/(food_pc_norm+fc12)+b3 Ineq_eff)(1−C) 1[C<1]','d_C C(1+μ_sec SEC_core) 1[C>0]'),
      ('T','Доверие','Восстановление²','Падение²','r_T(Tmax−T) 1[T<1]','d_T[a1 Gap+a2 Ineq_eff+a3 Ceff+a4 fc12/(food_pc_norm+fc12)+a5(1−Geff)+a6 CollapseRisk] 1[T>0]'),
      ('G','Управляемость','Восстановление²','Снижение²','r_G(Gmax−G) 1[G<1]','d_G Lctrl/(1+Teff) 1[G>0]'),
      ('U_pop','Интегратор\nоценки населения','Поток оценки³','','w_n',''),
      ('U_elit','Интегратор\nоценки владельцев','Поток оценки³','','w_e','')]
    st=pd.read_csv(D/'states.csv').set_index('code')
    assert set(st.index)=={e[0] for e in fields} and len(st)==16
    names={'A_pop':'A_{pub}','Bg':'B_g','R':'E_{res}','Ph':'R_{Ph}','Fs':'F_s','L_arb':'L_{arb}','L_sol':'L_{sol}','U_pop':'U_n','U_elit':'U_e'}
    diagram='SFD_V9_KERNEL_RECONSTRUCTED'
    led=[]
    plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none','svg.hashsalt':'SDR54'})
    fig,axs=plt.subplots(1,2,figsize=(12.6,8.0))
    fig.subplots_adjust(left=.025,right=.975,top=.855,bottom=.15,wspace=.09)
    fig.suptitle('Запасы, потоки и интеграторы базовой модели',fontsize=17,y=.975)
    fig.text(.5,.922,'Прямоугольник — запас или интегратор · клапан — слагаемое изменения · облако — внешняя граница · точки — информационная связь',ha='center',fontsize=9)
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
    fig.text(.26,.875,'Капитал · бюджет · ресурсы · население',ha='center',fontsize=11)
    fig.text(.74,.875,'Земля · институты · оценочные индексы',ha='center',fontsize=11)
    fig.text(.04,.096,'¹ Слагаемое восстановления плодородия имеет знак (1 − плодородие).',fontsize=8)
    fig.text(.04,.068,'² Пунктир — знаковый вклад в динамику индекса. Ветви включаются по условиям исполняемого шага.',fontsize=8)
    fig.text(.04,.040,'³ Накопление знаковой оценки. Уравнения, пороги и финансовые зависимости — раздел А Supplement и реестр.',fontsize=8)
    fig.savefig(O/'figures/svg'/f'{diagram}.svg',metadata={'Date':None})
    fig.savefig(O/'figures/png'/f'{diagram}.png',dpi=320)
    plt.close(fig)
    pd.DataFrame(led).to_csv(O/'STOCK_FLOW_LEDGER.csv',index=False)
def main():
    cld(); overview(); stock(); overlay()
    pd.DataFrame(edges).to_csv(O/'EDGE_LEDGER.csv',index=False)
    pd.DataFrame(loops).to_csv(O/'LOOP_LEDGER.csv',index=False)
    sel=pd.DataFrame(edges)
    sel=sel[sel.figure.eq('CLD_V9_KERNEL_RECONSTRUCTED_FINAL')].copy()
    sel['saturation']=sel.apply(lambda x: 'strict upper/lower clip gives zero derivative; equality is a kink' if x.edge_id.endswith(':28') else 'depends on cited branch; no implied global sign',axis=1)
    sel['evidence']='canonical AST and local partial derivatives'
    sel.to_csv(O/'CLD_EDGE_LEDGER.csv',index=False)
    pd.DataFrame(loops).to_csv(O/'CLD_LOOP_LEDGER.csv',index=False)
if __name__=='__main__':main()






