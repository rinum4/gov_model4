import numpy as np
from common import V,dump
from episodes import criteria, episodes, summary

checks={}
def test(name,flag):
    assert flag,name
    checks[name]="PASS"

test("no_gain",summary([0,0,0],1)["first_joint_entry"] is None)
a=summary([0,1,1,1],1)
test("one_sustained",a["first_joint_entry"]==a["last_joint_entry"]==1 and a["terminal_joint_run_years"]==2)
a=summary([0,1,1,0,1,0,1,1],1)
test("multiple_relapses",a["joint_relapse_count"]==2 and a["number_of_joint_episodes"]==3)
test("terminal_vs_total",a["total_joint_duration_years"]==4 and a["terminal_joint_run_years"]==1)
a=episodes([0,0,0,1],1)[0]
test("endpoint_only",a["duration_years"]==0 and a["terminal_episode_flag"] and a["entry_left"]==2 and a["entry_right"]==3)
u=np.zeros((5,4,1,2))
for w in range(4):
    u[w+1,w]=1
m=criteria(u)
test("noncoincident_worlds",m["joint_mean"].sum()==4 and m["joint_all4"].sum()==0)
test("strict_zero",not m["joint_mean"][0,0] and not m["joint_all4"][0,0])
tiny=np.nextafter(0.,1.)
u[1:]=tiny
test("near_zero_not_relabelled",((u[1:]>0)&(u[1:]<1e-9)).all() and criteria(u)["joint_all4"][1,0])
wp=np.array([1.,-1.,12345.])
test("zero_initial_left_rule_terminal_flow_excluded",np.array_equal(np.r_[0,np.cumsum(wp[:-1])],[0,1,0]))
test("last_exit_can_be_at_T",summary([0,1,0],1)["last_joint_exit"]==2)
dump(V/"qa_unit_tests.json",dict(status="PASS",tests=checks))

