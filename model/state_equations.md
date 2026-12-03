# Исполняемые уравнения V9

Сначала aux из состояния на t, затем расчёт всех правых частей, явный Эйлер и нижние границы. В V9.1 исходный EP/run.py добавляет возобновляемый поток и изменяет фактическую добычу. В V9.2 model.py заменяет входы в четыре капитальных уравнения и физически ограничивает ввод. См. исходные адаптеры в sources.

```python
def aux(self) -> Dict[str, float]:
        p = self.p
        s = self.s

        # Bounded stocks
        Ceff = clamp(s.C, 0.0, 1.0)
        Geff = clamp(s.G, 0.0, 1.0)
        Teff = clamp(s.T, 0.0, 1.0)
        Peff = max(p.eps, s.P)
        
        A_tot = s.A + s.A_pop #+

        # Technology / capital share
        aplha = (
            p.aplha0
            # + p.aplhaA * safe_div(s.A, s.A + p.A12, p.eps) #-
            + p.aplhaA * safe_div(A_tot, A_tot + p.A12, p.eps) #+
            + p.aplhaH * safe_div(s.H, s.H + p.H12, p.eps)
            + p.aplhaQ * safe_div(s.Q, s.Q + p.Q12, p.eps)
        )

        # Employment structure
        s_task_A = math.exp(-p.kQ * s.Q)
        # s_task_R = math.exp(-p.kA * s.A - p.kH * s.H)
        s_task_R = math.exp(-p.kA * A_tot - p.kH * s.H) #+
        PK = p.sK * s.P
        PA = p.s0A * s.P * s_task_A
        PW = p.s0W * s.P * s_task_R
        PU = max(0.0, s.P - PK - PW - PA)
        U = safe_div(PU, max(s.P, p.eps), p.eps)

        # Resource quality and efficiency
        R_frac = max(0.0, safe_div(s.R, p.R0, p.eps))
        qR = p.q_min + (1.0 - p.q_min) * (R_frac ** p.gamma)
        Eff_gain = (
            # p.weA * safe_div(s.A, s.A + p.A12, p.eps)   #-
            p.weA * safe_div(A_tot, A_tot + p.A12, p.eps) #+
            + p.weH * safe_div(s.H, s.H + p.H12, p.eps)
            + p.wEQ * safe_div(s.Q, s.Q + p.Q12, p.eps)
        )
        eta = max(1.0 + 1e-6, p.eta_min + (p.eta0 - p.eta_min) * (qR ** p.beta) * (1.0 + p.s_eta * Eff_gain))

        # Energy system
        # KE = 1.0 + p.kappaA * s.A + p.kappaH * s.H #-
        KE = 1.0 + p.kappaA * A_tot + p.kappaH * s.H #+ 
        Eg_requested = p.e0 * (KE ** p.phi) * qR
        ResourceUse_requested = p.kR_gross * Eg_requested
        ResourceUse = min(ResourceUse_requested, s.R / p.dt)
        Eg = ResourceUse / p.kR_gross
        Enet = Eg * (1.0 - 1.0 / eta)
        # EA = p.epsA * s.A #-
        EA = p.epsA * A_tot #+  
        EH = p.epsH * s.H
        EQ = p.epsQ * s.Q
        Etech = EA + EH + EQ
        Eavail = max(0.0, Enet - Etech)
        Eag = p.sE_ag * Eavail
        Ehouse = p.sE_house * Eavail
        ER = p.sE_R * Eavail
        Esec = p.sE_sec * Eavail
        Eneed = p.eP * s.P + p.eY * (0.0)  # temporary, updated after Y

        # Agriculture / land
        # Kp = 1.0 + p.kappa_pA * s.A + p.kappa_pH * s.H  #-
        Kp = 1.0 + p.kappa_pA * A_tot + p.kappa_pH * s.H  #+ 
        Pext = p.p0 * (Kp ** p.psi) * safe_div(s.Ph, s.Ph + p.P12, p.eps)
        Pext_requested = Pext
        Pext = min(Pext_requested, s.Ph / p.dt)
        Efert = p.ro_fert * Eag
        Fprod = min(p.kappaE * Efert, p.kappaP * Pext)
        fEag = safe_div(Eag, Eag + p.Eag12, p.eps) ** p.chi
        ffert = safe_div(Fprod, Fprod + p.F12, p.eps)
        Yld = p.Yld0 * fEag * ffert * s.Fs
        Lfood = max(0.0, s.L_arb - s.L_sol - p.L_other)
        Food = Lfood * Yld
        food_pc = Food * (1.0 - p.waste) / Peff
        food_pc_norm = safe_div(food_pc, p.food_pc0, p.eps)

        # Social / governance stabilization
        Ineq = None  # set after income block
        Ineq_eff = None
        Gap = None
        m = clamp(p.m0 + p.muU * U, p.mmin, p.mmax)
        f_stab = None
        Lctrl = None
        CollapseRisk = None

        # Production / incomes (depends on food and stabilization)
        # temporary placeholders for first pass using current T/G/C only
        f_stab = p.f_stab_min + (1.0 - p.f_stab_min) * (
            (safe_div(Teff, Teff + p.T12, p.eps) ** p.omegaT)
            * (safe_div(Geff, Geff + p.G12, p.eps) ** p.omegaG)
            * (1.0 / (1.0 + p.kappaC * Ceff))
        )
        YA = p.yyA * m * (safe_div(Ehouse, Ehouse + p.EH12, p.eps) ** p.alphaA) * (1.0 / (1.0 + p.kappaC * Ceff))
        YR = p.yyR * (safe_div(ER, ER + p.ER12, p.eps) ** p.alphaR) * (safe_div(Lfood, Lfood + p.L12, p.eps) ** p.lambda_) * f_stab
        Y = YR + YA
        Eneed = p.eP * s.P + p.eY * Y

        # Budget / income / inequality
        Cost_maint = p.cA * s.A + p.cH * s.H + p.cQ * s.Q
        # Cost_sec = p.csec * Ceff #нужно только в режиме fortless
        Cost_sec = 0.0
        kA_priv = safe_div(s.A, A_tot, p.eps) #+
        Cost_maint_pop = p.cA * s.A_pop
        # Rent = max(0.0, aplha * Y - Cost_maint - Cost_sec)         #-
        Rent = max(0.0, aplha * Y * kA_priv - Cost_maint - Cost_sec) #+
        Rent_pop = max(0.0, aplha * Y * (1.0 - kA_priv) - Cost_maint_pop) #+
        
        Div_priv = max(0.0, p.gamma_priv * Rent)
        TaxK = p.taxK_rate * Rent
        wagePool = (1.0 - aplha) * Y
        TaxW = p.taxW_rate * wagePool
        wagePool_net = max(0.0, wagePool - TaxW)
        Bg_plus = max(0.0, s.Bg)
        Itot = p.lambda_spend * p.thta_inv * Bg_plus
        SEC = p.lambda_spend * p.theta_sec * Bg_plus
        SVC = p.lambda_spend * p.thetaSVC * Bg_plus
        TU = p.lambda_spend * p.thetaU * Bg_plus
        
        # private reinvestment loop
        # Rent_net = Rent - TaxK - Div_priv
        Rent_net_pre_priv = Rent - TaxK - Div_priv
        I_priv = p.theta_priv_inv * max(0.0, Rent_net_pre_priv)
        I_priv_A = p.theta_priv_A * I_priv
        I_priv_H = p.theta_priv_H * I_priv
        I_priv_Q = p.theta_priv_Q * I_priv
        Rent_net = Rent_net_pre_priv - I_priv
        
        cm = min((max(0.0, wagePool_net) + TU + SVC + Div_priv) / Peff, 1.0)
        cm_norm = safe_div(cm, p.cm0, p.eps)
        Gap = max(0.0, (p.c_star - cm) / p.c_star)
        yyK = Rent_net / (PK + p.eps)
        yyW = wagePool_net / (PW + PA + p.eps)
        yy_elit = Rent_net / (PK + p.eps)
        yy_elit_norm = safe_div(yy_elit, p.yy_elit0, p.eps)
        Ineq = yyK / (yyW + p.eps)
        Ineq_eff = Ineq / (Ineq + p.Ineq12)

        # Updated higher-level controls
        Lctrl = p.L0 + p.l1 * Gap + p.l2 * Ineq_eff + p.l3 * U + p.l4 * m
        # CollapseRisk = 0.4 * 0.5 / (food_pc + 0.5) + 0.4 * 0.4 / (s.G + 0.4) + 0.2 * s.C / (s.C + 0.35)
        CollapseRisk = 0.4 * 0.5 / (food_pc_norm + 0.5) + 0.4 * 0.4 / (s.G + 0.4) + 0.2 * s.C / (s.C + 0.35) # dim correction
        SEC_core = SEC / (SEC + p.SEC12)
        SEC_norm = safe_div(SEC , p.SEC0, p.eps) # dim correction
        b_cm = p.b0 * (1.0 / (1.0 + (min(max(0.0, cm) / p.cb12, 1000.0) ** p.xi_b)))
        d = p.d0 * (1.0 + p.delta_f * p.fd12 / (food_pc + p.fd12) + p.delta_E * p.Ed12 / (Ehouse + p.Ed12) + p.delta_C * Ceff)
        Birth = b_cm * s.P
        Deaths = d * s.P

        welfare_flow = p.ww_cm * cm_norm + p.ww_f * food_pc_norm + p.ww_t * s.T + p.ww_c * (1.0 - s.C) - p.ww_cr * CollapseRisk
        # elite_flow = p.wy * yy_elit_norm + p.ws * SEC_core - p.wc * s.C - p.wsec * SEC - p.wr * CollapseRisk
        elite_flow = p.wy * yy_elit_norm + p.ws * SEC_core - p.wc * s.C - p.wsec * SEC_norm - p.wr * CollapseRisk # dim correction

        return {
            "A": s.A,
            "A_pop": s.A_pop, #+
            "A_tot": A_tot,   #+
            "Bg": s.Bg,
            "Ceff": Ceff,
            "Geff": Geff,
            "Teff": Teff,
            "Peff": Peff,
            "aplha": aplha,
            "PK": PK,
            "PA": PA,
            "PW": PW,
            "PU": PU,
            "U": U,
            "R_frac": R_frac,
            "qR": qR,
            "Eff_gain": Eff_gain,
            "eta": eta,
            "KE": KE,
            "Eg": Eg,
            "Enet": Enet,
            "Eg_requested": Eg_requested,
            "ResourceUse_requested": ResourceUse_requested,
            "ResourceUse": ResourceUse,
            "Pext_requested": Pext_requested,
            "EA": EA,
            "EH": EH,
            "EQ": EQ,
            "Etech": Etech,
            "Eavail": Eavail,
            "Eag": Eag,
            "Ehouse": Ehouse,
            "ER": ER,
            "Esec": Esec,
            "Eneed": Eneed,
            "Kp": Kp,
            "Pext": Pext,
            "Efert": Efert,
            "Fprod": Fprod,
            "fEag": fEag,
            "ffert": ffert,
            "Yld": Yld,
            "Lfood": Lfood,
            "Food": Food,
            "food_pc": food_pc,
            "food_pc_norm": food_pc_norm,
            "m": m,
            "f_stab": f_stab,
            "YA": YA,
            "YR": YR,
            "Y": Y,
            "kA_priv": kA_priv, #+
            "Cost_maint": Cost_maint,
            "Cost_maint_pop": Cost_maint_pop, #+
            "Cost_sec": Cost_sec,
            "Rent": Rent,
            "Rent_pop": Rent_pop, #+
            "Div_priv": Div_priv,
            "TaxK": TaxK,
            "TaxW": TaxW,
            "wagePool": wagePool,
            "wagePool_net": wagePool_net,
            "Bg_plus": Bg_plus,
            "Itot": Itot,
            "SEC": SEC,
            "SVC": SVC,
            "TU": TU,
            "Rent_net": Rent_net,
            "Rent_net_pre_priv": Rent_net_pre_priv,
            "I_priv": I_priv,
            "I_priv_A": I_priv_A,
            "I_priv_H": I_priv_H,
            "I_priv_Q": I_priv_Q,
            "cm": cm,
            "cm_norm": cm_norm,
            "Gap": Gap,
            "yyK": yyK,
            "yyW": yyW,
            "yy_elit": yy_elit,
            "yy_elit_norm": yy_elit_norm,
            "Ineq": Ineq,
            "Ineq_eff": Ineq_eff,
            "Lctrl": Lctrl,
            "CollapseRisk": CollapseRisk,
            "SEC_core": SEC_core,
            "b_cm": b_cm,
            "d": d,
            "Birth": Birth,
            "Deaths": Deaths,
            "welfare_flow": welfare_flow,
            "elite_flow": elite_flow,
        }

def step(self) -> Dict[str, float]:
        p = self.p
        s = self.s
        a = self.aux()
        dt = p.dt

        # Differential equations
        # dA = a["Itot"] * p.thetaA + a["I_priv_A"] - s.A / p.tauA #-
        dA = a["I_priv_A"] - s.A / p.tauA #+
        dA_pop = a["Itot"] - s.A_pop / p.tauA #+
        # dH = a["Itot"] * p.thetaH + a["I_priv_H"] - s.H / p.tauH #-
        dH = a["I_priv_H"] - s.H / p.tauH #+
        # dQ = a["Itot"] * p.thetaQ + a["I_priv_Q"] - s.Q / p.tauQ #-
        dQ = a["I_priv_Q"] - s.Q / p.tauQ #+
        
        # dBg = a["TaxK"] + a["TaxW"] - (a["TU"] + a["SVC"] + a["SEC"] + a["Itot"]) #-
        dBg_down = 0.0 #+
        if s.Bg > 0.0: #+
            dBg_down = a["TU"] + a["SVC"] + a["SEC"] + a["Itot"]    #+ 
            
        dBg = (a["TaxK"]
               + a["TaxW"]
               + a["Rent_pop"]
               - dBg_down #+
            )

        conflict_up = 0.0
        if s.C < 1.0:
            # conflict_up = p.rC * (p.b1 * a["Gap"] + p.b2 * p.fc12 / (a["food_pc"] + p.fc12) + p.b3 * a["Ineq_eff"]) * (1.0 - s.C)
            conflict_up = p.rC * (p.b1 * a["Gap"] + p.b2 * p.fc12 / (a["food_pc_norm"] + p.fc12) + p.b3 * a["Ineq_eff"]) * (1.0 - s.C) # dim correction
        conflict_down = 0.0
        if s.C > 0.0:
            conflict_down = p.dC * s.C * (1.0 + p.mu_sec * a["SEC_core"]  ) # dim correction
        dC = conflict_up - conflict_down

        dFs = p.r_soil * (1.0 - s.Fs) - p.d_soil * a["Fprod"]

        dG_up = p.rG * (p.Gmax - s.G) if s.G < 1.0 else 0.0
        dG_down = p.dG * a["Lctrl"] / (1.0 + a["Teff"]) if s.G > 0.0 else 0.0
        dG = dG_up - dG_down

        dL_arb = -s.L_arb * 0.002
        dL_sol = p.gamma_sol * max(0.0, a["Eneed"] - a["Enet"]) - s.L_sol / p.tau_sol
        dP = a["Birth"] - a["Deaths"]
        dPh = -a["Pext"]
        dR = -a["ResourceUse"]

        dT_up = p.rT * (p.Tmax - s.T) if s.T < 1.0 else 0.0
        dT_down = 0.0
        if s.T > 0.0:
            dT_down = p.dT * (
                p.a1 * a["Gap"]
                + p.a2 * a["Ineq_eff"]
                + p.a3 * a["Ceff"]
                # + p.a4 * (p.fc12 / (a["food_pc"] + p.fc12))
                + p.a4 * (p.fc12 / (a["food_pc_norm"] + p.fc12)) # dim correction
                + p.a5 * (1.0 - a["Geff"])
                + p.a6 * a["CollapseRisk"]
            )
        dT = dT_up - dT_down

        dU_elit = a["elite_flow"]
        dU_pop = a["welfare_flow"]

        # Euler update
        s.A += dt * dA
        s.A_pop += dt * dA_pop  #+
        s.H += dt * dH
        s.Q += dt * dQ
        s.Bg += dt * dBg
        s.C += dt * dC
        s.Fs += dt * dFs
        s.G += dt * dG
        s.L_arb += dt * dL_arb
        s.L_sol += dt * dL_sol
        s.P += dt * dP
        s.Ph += dt * dPh
        s.R += dt * dR
        s.T += dt * dT
        s.U_elit += dt * dU_elit
        s.U_pop += dt * dU_pop

        # Soft bounds for physical sense
        s.A = max(0.0, s.A)
        s.A_pop = max(0.0, s.A_pop) #+
        s.Bg = max(0.0, s.Bg) #+
        s.H = max(0.0, s.H)
        s.Q = max(0.0, s.Q)
        s.Fs = max(0.0, s.Fs)
        s.L_arb = max(0.0, s.L_arb)
        s.L_sol = max(0.0, s.L_sol)
        s.P = max(p.eps, s.P)
        s.Ph = max(0.0, s.Ph)
        s.R = max(0.0, s.R)
        s.T = max(0.0, s.T)
        s.G = max(0.0, s.G)
        s.C = max(0.0, s.C)

        out = {"time": None, **a, **asdict(s)}
        return out
```
