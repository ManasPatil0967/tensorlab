"""Comparable architecture and split, not identical RNG or parameter initialization."""
import csv,sys,torch
from torch import nn
from torch.utils.data import TensorDataset,DataLoader
def load(p):
    with open(p) as f: rows=[[int(v) for v in r] for r in csv.reader(f)]
    a=torch.tensor(rows);return TensorDataset(a[:,1:].double()/255,a[:,0].long())
torch.manual_seed(42);torch.set_num_threads(1)
train,test=load(sys.argv[1]),load(sys.argv[2]);model=nn.Sequential(nn.Linear(784,64),nn.ReLU(),nn.Linear(64,10)).double()
for layer in model:
    if isinstance(layer,nn.Linear):nn.init.kaiming_normal_(layer.weight);nn.init.zeros_(layer.bias)
opt=torch.optim.Adam(model.parameters(),lr=.001);loss_fn=nn.CrossEntropyLoss()
for epoch in range(int(sys.argv[3]) if len(sys.argv)>3 else 5):
    total=0
    for x,y in DataLoader(train,batch_size=32,shuffle=True):
        opt.zero_grad();loss=loss_fn(model(x),y);loss.backward();opt.step();total+=loss.item()*len(y)
    print(epoch+1,total/len(train))
with torch.no_grad():
    x,y=test.tensors;print('held_out_accuracy',(model(x).argmax(1)==y).double().mean().item())
