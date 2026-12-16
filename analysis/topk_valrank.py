import numpy as np, json
from autosearch.cheap_models.store import load_probs, balanced_accuracy
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut
S=load_probs('stack_all.npz'); O=S['order']; M=list(S['models'])
def build(which,mem):
    yl='yval' if which=='val' else 'y'
    return {s:(np.concatenate([np.asarray(S[which][s][m],np.float64) for m in mem],1),np.asarray(S[yl][s])) for s in O}
def pooled(per):
    return (np.vstack([per[s][0] for s in O]),np.concatenate([per[s][1] for s in O]),
            np.concatenate([np.full(len(per[s][1]),i) for i,s in enumerate(O)]))
def lr_honest(mem,Cs=(0.03,0.1,0.3,1.0)):
    pv=build('val',mem); pt=build('honest',mem); Xv,yv,gv=pooled(pv)
    bC,bcv=None,-1
    for C in Cs:
        b=[]
        for tr,te in LeaveOneGroupOut().split(Xv,yv,gv):
            sc=StandardScaler().fit(Xv[tr]); clf=LogisticRegression(max_iter=2000,C=C).fit(sc.transform(Xv[tr]),yv[tr])
            b.append(balanced_accuracy(yv[te],clf.predict(sc.transform(Xv[te]))))
        if np.mean(b)>bcv: bcv,bC=float(np.mean(b)),C
    sc=StandardScaler().fit(Xv); clf=LogisticRegression(max_iter=2000,C=bC).fit(sc.transform(Xv),yv)
    per={s:balanced_accuracy(pt[s][1],clf.predict(sc.transform(pt[s][0]))) for s in O}
    return dict(test=100*np.mean([per[s] for s in O]),C=bC,cv=100*bcv,per={s:100*per[s] for s in O})
def corr(which,yk,m): return np.concatenate([(S[which][s][m].argmax(1)==S[yk][s]).astype(int) for s in O])
test_acc={m:corr('honest','y',m).mean()*100 for m in M}
val_acc ={m:corr('val','yval',m).mean()*100 for m in M}
rank_test=sorted(M,key=lambda m:-test_acc[m]); rank_val=sorted(M,key=lambda m:-val_acc[m])
K=[2,5,10,20,36,52]; R={'grid':K}
for name,rk in [('rank_on_E (peeked, reproduces paper)',rank_test),('rank_on_validation (held-out)',rank_val)]:
    rows={k:lr_honest(rk[:k]) for k in K}; R[name]={k:{x:rows[k][x] for x in('test','C','cv')} for k in K}
    print(name); [print(f'  k={k:2d} test {rows[k]["test"]:.2f}  inner-CV(val) {rows[k]["cv"]:.2f}  C={rows[k]["C"]}') for k in K]
    kb=max(K,key=lambda k:(rows[k]['cv'],-k)); print(f'  -> k chosen on validation CV: {kb}  test {rows[kb]["test"]:.2f}')
    R[name]['k_val']=kb; R[name]['per_subject_kval']=rows[kb]['per']
print('top-10 by val:',rank_val[:10]); print('top-10 by E  :',rank_test[:10])
R['top10_val']=rank_val[:10]; R['top10_E']=rank_test[:10]
json.dump(R,open('topk_valrank_results.json','w'),indent=1,default=float)
