"""How abruptly does each wrist teacher turn? No camera; each teacher drives itself on 30 scenes.

    python -m scripts.teacher_smoothness
"""
import numpy as np, torch
from grasp.env import GraspBatch
from grasp.ppo import ActorCritic
from grasp.expert import expert_action
torch.set_num_threads(1)
for name in ("ppo_latest","scripted"):
    env=GraspBatch(30,seed=777,cfg={"rand":True,"yaw":True,"wrist":True,"expert_smooth":True})
    net=ActorCritic.load("runs/ppo_m2_wrist2_s0/latest.pt").eval()
    R=[];prev=None;J=[]
    for t in range(150):
        if name=="scripted": a=np.array([expert_action(env,i) for i in range(30)])
        else:
            with torch.no_grad(): a=net.act_mean(torch.from_numpy(env.obs)).clamp(-1,1).numpy()
        y=np.array([np.degrees(env.rel_yaw(i)) for i in range(30)]); op=np.array([env.grip[i]>0 for i in range(30)])
        done=env.step(a)[2]
        R+= [(y[i],a[i,4]) for i in range(30) if op[i]]
        if prev is not None: J+=[abs(a[i,4]-prev[0][i])>0.5 for i in range(30) if op[i] and prev[1][i]]
        prev=(a[:,4].copy(),op&~done)
    R=np.array(R); s=abs(R[:,0])<5
    print(name,"steps",len(R),"| near lined up (<5 deg): mean|turn| %.2f, share at full speed(>0.9) %.2f"%(abs(R[s,1]).mean(),(abs(R[s,1])>.9).mean()),"n",s.sum(),"| turn away from cube %.2f"%((R[:,0]*R[:,1]<0)[abs(R[:,0])>5].mean()),"| jumps>0.5 %.2f"%np.mean(J), "| median |yaw| %.1f"%np.median(abs(R[:,0])))
