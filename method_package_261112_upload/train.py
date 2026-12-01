"""Portable current four-arm training entrypoint. No paths into old experiments."""
import argparse
from pathlib import Path
from core import ROOT,setup

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--stage',choices=['prepare','train'],default='train')
    ap.add_argument('--cache-root',type=Path,default=ROOT/'cache36multinoise')
    ap.add_argument('--run-name',default='runs_current_multinoise')
    ap.add_argument('--epochs',type=int,default=60)
    ap.add_argument('--seed',type=int,default=2027)
    ap.add_argument('--weighted-depth',action='store_true')
    args=ap.parse_args();device=setup()
    if args.stage=='prepare':
        from prepare_data import generate36,prepare_cache
        from prepare_multinoise import run
        generate36(device);prepare_cache(36,device);run(device)
    else:
        from train_models import train
        train('36multinoise',device,epochs=args.epochs,warm_epochs=0,width=512,
              seed=args.seed,run_name=args.run_name,balanced=True,
              initial_checkpoint=ROOT/'weights/initializers/common_head512.pt',
              multinoise_selection=True,weighted_depth=args.weighted_depth,
              cache_root=args.cache_root)
if __name__=='__main__':main()
