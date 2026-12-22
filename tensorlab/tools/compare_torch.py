"""Optional independent oracle: pip install torch in a virtual environment."""
import subprocess,sys
import torch
import torch.nn.functional as F
exe=sys.argv[1]
rows={r.split(',')[0]:[float(v) for v in r.split(',')[1:]] for r in subprocess.check_output([exe],text=True).splitlines()}
def t(v):return torch.tensor(v,dtype=torch.float64,requires_grad=True)
a=t([[1,2,3],[4,5,6]]);w=t([[.2,-.3],[.4,.1],[-.5,.7]]);b=t([.1,-.2]);z=a@w+b;l=F.cross_entropy(z,torch.tensor([0,1]));l.backward()
x=t([[[[1,2,3],[4,5,6],[7,8,9]]]]);k=t([[[[1,0],[0,1]]]]);c=F.conv2d(x,k);c.sum().backward()
for key,expected in dict(logits=z,loss=l,a_grad=a.grad,w_grad=w.grad,b_grad=b.grad,conv=c,x_grad=x.grad,k_grad=k.grad).items():
    torch.testing.assert_close(torch.tensor(rows[key],dtype=torch.float64),expected.detach().flatten(),atol=1e-10,rtol=1e-9)
    print(key,'PASS')
