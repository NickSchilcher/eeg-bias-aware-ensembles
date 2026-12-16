"""Prepare BCIC IV-2a for every model in this repo (writes data/prepared/data_final/A0{s}.npz).

Copy of the script that produced the data used in the paper (originally eegencoder_prep/save_chunk.py),
following the EEGEncoder / ATCNet loader: first 22 channels, 1.5-6 s after the trial marker (1125 samples),
all trials kept (no artefact rejection), labels 0-3, per-channel StandardScaler fitted on session T only.

    python data/download_bciciv2a.py          # fetch A0{1..9}{T,E}.mat into data/raw/
    python data/prepare_data.py 1 9           # subjects 1..9
"""
import os, sys, numpy as np, scipy.io as sio
from sklearn.preprocessing import StandardScaler
_HERE=os.path.dirname(os.path.abspath(__file__))
DATA=os.environ.get("BCIC2A_RAW",os.path.join(_HERE,"raw")+os.sep)
OUT=os.environ.get("EE_OUT",os.path.join(_HERE,"prepared","data_final")+os.sep)
os.makedirs(OUT,exist_ok=True)
FS=250;WIN=7*FS;T1,T2=int(1.5*FS),int(6*FS);N_CH=22
def load(path):
    a=sio.loadmat(path)["data"];X=np.zeros((288,N_CH,WIN));yv=np.zeros(288,int);k=0
    for ii in range(a.size):
        run=a[0,ii][0,0];aX,at,ay=run[0],run[1].ravel(),run[2].ravel()
        for tr in range(at.size):
            s=int(at[tr]);X[k]=aX[s:s+WIN,:N_CH].T;yv[k]=int(ay[tr]);k+=1
    return X[:k,:,T1:T2],(yv[:k]-1).astype(int)
lo,hi=(int(sys.argv[1]),int(sys.argv[2])) if len(sys.argv)>2 else (1,9)
for s in range(lo,hi+1):
    Xtr,ytr=load(f"{DATA}A{s:02d}T.mat");Xte,yte=load(f"{DATA}A{s:02d}E.mat")
    Xtr=Xtr.reshape(-1,1,N_CH,Xtr.shape[-1]);Xte=Xte.reshape(-1,1,N_CH,Xte.shape[-1])
    for j in range(N_CH):
        sc=StandardScaler();sc.fit(Xtr[:,0,j,:])
        Xtr[:,0,j,:]=sc.transform(Xtr[:,0,j,:]);Xte[:,0,j,:]=sc.transform(Xte[:,0,j,:])
    np.savez_compressed(f"{OUT}A{s:02d}.npz",X_train=Xtr.astype(np.float32),y_train=ytr,
                        X_test=Xte.astype(np.float32),y_test=yte)
    print(f"saved A{s:02d}  train{Xtr.shape} test{Xte.shape}",flush=True)
