"""Small molecular GINE and AttentiveFP with a regression mean and two quantile heads."""
from functools import lru_cache
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import AttentiveFP,GINEConv,global_mean_pool
from rdkit import Chem
from features import ROOT,variants

def graph(mol):
    atoms=[[a.GetAtomicNum()/100,a.GetTotalDegree()/6,a.GetFormalCharge()/3,int(a.GetHybridization())/8,
            a.GetIsAromatic(),a.IsInRing(),a.GetTotalNumHs()/4,int(a.GetChiralTag())/4] for a in mol.GetAtoms()]
    edges=[]
    bonds=[]
    for b in mol.GetBonds():
        i,j=b.GetBeginAtomIdx(),b.GetEndAtomIdx()
        feat=[b.GetBondTypeAsDouble()/3,b.GetIsConjugated(),b.IsInRing(),int(b.GetStereo())/6]
        edges.extend([(i,j),(j,i)])
        bonds.extend([feat,feat])
    return Data(x=torch.tensor(atoms,dtype=torch.float),edge_index=torch.tensor(edges,dtype=torch.long).reshape(-1,2).T.contiguous(),
                edge_attr=torch.tensor(bonds,dtype=torch.float).reshape(-1,4))

@lru_cache(maxsize=1)
def graphs(name):
    smiles=pd.read_csv(ROOT/"splits"/name/"molecules.csv").smiles
    return [graph(Chem.MolFromSmiles(s)) for s in smiles],smiles.to_numpy()

class Net(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        if kind=="GINE":
            self.encoder=nn.Linear(8,64)
            self.layers=nn.ModuleList([GINEConv(nn.Sequential(nn.Linear(64,64),nn.ReLU(),nn.Linear(64,64)),edge_dim=4) for _ in range(3)])
        else:
            self.encoder=AttentiveFP(8,64,64,4,3,2,.1)
        self.head=nn.Sequential(nn.Linear(64,64),nn.ReLU(),nn.Dropout(.15),nn.Linear(64,3))

    def forward(self,batch):
        if self.kind=="GINE":
            h=self.encoder(batch.x)
            for conv in self.layers:
                h=h+F.relu(conv(h,batch.edge_index,batch.edge_attr))
            h=global_mean_pool(h,batch.batch)
        else:
            h=self.encoder(batch.x,batch.edge_index,batch.edge_attr,batch.batch)
        return self.head(h),h

def graph_outputs(name,method,fit,query,y,cls,seed,path,key):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    original,smiles=graphs(name)
    net=Net(method).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    labels=y[fit]
    mean,scale=(0.,1.) if cls else (float(labels.mean()),max(1e-6,float(labels.std())))
    subset=[]
    for i in fit:
        g=original[i].clone()
        g.y=torch.tensor([(y[i]-mean)/scale],dtype=torch.float)
        subset.append(g)
    start=0
    if path.exists():
        state=torch.load(path,map_location=device,weights_only=True)
        assert state["key"]==key
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        start=state["epoch"]
    for epoch in range(start,30):
        torch.manual_seed(seed+epoch)
        net.train()
        for batch in DataLoader(subset,batch_size=32,shuffle=True):
            batch=batch.to(device)
            out,_=net(batch)
            if cls:
                loss=F.binary_cross_entropy_with_logits(out[:,0],batch.y)
            else:
                err=batch.y[:,None]-out[:,1:]
                levels=err.new_tensor([.05,.95])
                loss=F.mse_loss(out[:,0],batch.y)+torch.maximum(levels*err,(levels-1)*err).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
            opt.step()
        tmp=path.with_suffix(".partial")
        torch.save(dict(key=key,epoch=epoch+1,net=net.state_dict(),opt=opt.state_dict()),tmp)
        tmp.replace(path)
    net.eval()
    torch.manual_seed(seed+10000)
    @torch.inference_mode()
    def evaluate(items):
        means=[]; stds=[]; qs=[]; latents=[]
        for batch in DataLoader(items,batch_size=32):
            out,h=net(batch.to(device))
            net.head.train()
            sample=torch.stack([net.head(h)[:,0] for _ in range(12)])
            net.head.eval()
            if cls:
                sample=torch.sigmoid(sample)
            means.append((sample.mean(0)*scale+mean).cpu().numpy())
            stds.append((sample.std(0,unbiased=False)*scale).cpu().numpy())
            qs.append((out[:,1:]*scale+mean).sort(dim=1).values.cpu().numpy())
            latents.append(h.cpu().numpy())
        return np.concatenate(means),np.concatenate(stds),np.concatenate(qs).T,np.concatenate(latents)
    pred,sigma,q,latent=evaluate(original)
    alt=[]
    for i in sorted(query):
        alt.extend(graph(m) for m in variants(Chem.MolFromSmiles(smiles[i])))
    values=evaluate(alt)[0] if alt else np.empty(0)
    return pred[query],sigma[query],q[:,query],latent,values
