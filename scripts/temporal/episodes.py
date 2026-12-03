"""Node-based duration and transition rules (no interpolation)."""
import numpy as np

def edges(mask):
    mask=np.asarray(mask,dtype=bool)
    flips=np.flatnonzero(mask[1:]!=mask[:-1])+1
    starts=[0] if mask[0] else []
    stops=[]
    for i in flips:
        (starts if mask[i] else stops).append(int(i))
    if mask[-1]:
        stops.append(len(mask))
    return list(zip(starts,stops))

def episodes(mask,h):
    T=(len(mask)-1)*h
    return [dict(start_time=i*h,end_time=min(j*h,T),duration_years=min(j*h,T)-i*h,
                 terminal_episode_flag=j==len(mask),entry_left=(i-1)*h if i else None,
                 entry_right=i*h,exit_left=(j-1)*h if j<len(mask) else None,
                 exit_right=j*h if j<len(mask) else None)
            for i,j in edges(mask)]

def summary(mask,h):
    items=episodes(mask,h)
    terminal=items[-1] if items and items[-1]["terminal_episode_flag"] else None
    complete=[e for e in items if not e["terminal_episode_flag"]]
    return dict(first_joint_entry=items[0]["start_time"] if items else None,
                first_joint_entry_left=items[0]["entry_left"] if items else None,
                last_joint_entry=items[-1]["start_time"] if items else None,
                last_joint_entry_left=items[-1]["entry_left"] if items else None,
                last_joint_exit=complete[-1]["exit_right"] if complete else None,
                last_joint_exit_left=complete[-1]["exit_left"] if complete else None,
                number_of_joint_episodes=len(items),
                total_joint_duration_years=sum(e["duration_years"] for e in items),
                longest_joint_episode_years=max((e["duration_years"] for e in items),default=0),
                terminal_joint_run_years=terminal["duration_years"] if terminal else 0,
                time_to_sustained_joint_gain=terminal["start_time"] if terminal else None,
                joint_relapse_count=len(complete),
                terminal_status="TERMINAL_JOINT_GAIN" if terminal else "NO_TERMINAL_JOINT_GAIN")

def criteria(u):
    """u: time × world × policy × group."""
    return {"joint_mean":(u.mean(axis=1)>0).all(axis=-1),
            "joint_all4":(u>0).all(axis=(1,3))}

