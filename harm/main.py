from engine import *
from plot import bars
import argparse,resource,sys
def main():
    arg=argparse.ArgumentParser()
    group=arg.add_mutually_exclusive_group(required=True)
    for f in ['demo','audit','quick','full','figures','verify']:group.add_argument('--'+f,action='store_true')
    group.add_argument('--experiment',choices=['E'+str(i) for i in range(11)])
    arg.add_argument('--out',default='results')
    arg.add_argument('--scoped',action='store_true',help='verify only the shipped revised experiments')
    arg.add_argument('--jobs',type=int,default=8,choices=range(1,9))
    arg.add_argument('--trajectory');arg.add_argument('--model')
    opt=arg.parse_args()
    o=Path(opt.out).resolve()
    if o==ROOT or (ROOT in o.parents and o.relative_to(ROOT).parts[0] in ['configs','harm','data','models','examples','expected','.venv','tests','docs','experiments','plotting']):arg.error('choose an output directory separate from inputs')
    o.mkdir(exist_ok=True,parents=True)
    t=time.perf_counter()
    if opt.demo or opt.audit:
        if opt.audit and not (opt.model and opt.trajectory):arg.error('provide --model and --trajectory')
        folder=o/('demo' if opt.demo else 'custom')
        folder.mkdir(exist_ok=True)
        result=demo(folder,opt.model,opt.trajectory)
        bars(folder/'peak.svg','Maximum surface speed (m/s)',list(pd.read_csv(folder/'events.csv').groupby('region').v.max().items()))
        result.update(wall_s=time.perf_counter()-t,peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//(1024 if sys.platform=='darwin' else 1))
        (folder/'run.json').write_text(json.dumps(result,indent=2))
        print(folder.name,result)
        return
    from experiments import execute
    execute(opt,o)
if __name__=='__main__':main()
