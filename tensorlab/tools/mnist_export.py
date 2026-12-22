"""Optional: pip install torch torchvision. Download MNIST once, export subsets."""
import argparse,csv,random
from pathlib import Path
from torchvision.datasets import MNIST
p=argparse.ArgumentParser();p.add_argument('--out',default='mnist');p.add_argument('--train',type=int,default=2048);p.add_argument('--test',type=int,default=512);p.add_argument('--seed',type=int,default=42);a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
for train,n,name in [(True,a.train,'train'),(False,a.test,'test')]:
    ds=MNIST(str(out/'raw'),train=train,download=True); ids=random.Random(a.seed+(not train)).sample(range(len(ds)),n)
    with (out/f'{name}.csv').open('w',newline='') as f:
        w=csv.writer(f)
        for i in ids:w.writerow([int(ds.targets[i]),*ds.data[i].flatten().tolist()])
    print(name,len(ids))
