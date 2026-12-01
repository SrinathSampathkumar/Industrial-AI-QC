import torch
from pathlib import Path

ckpt_path = Path('runs/detect/runs/mvtec/yolo11s_mvtec73_v3_balanced/weights/last.pt')
print(f'File: {ckpt_path}')
print(f'Size: {ckpt_path.stat().st_size:,} bytes')

try:
    ckpt = torch.load(str(ckpt_path), map_location='cpu', weights_only=False)
    print(f'\nCheckpoint keys: {list(ckpt.keys())}')
    print(f'Epoch stored:    {ckpt.get("epoch", "NOT FOUND")}')
    print(f'Best fitness:    {ckpt.get("best_fitness", "NOT FOUND")}')
    print(f'Model present:   {"model" in ckpt}')
    print(f'Optimizer present: {"optimizer" in ckpt and ckpt["optimizer"] is not None}')
    print(f'EMA present:     {"ema" in ckpt and ckpt["ema"] is not None}')
    print(f'Updates:         {ckpt.get("updates", "NOT FOUND")}')
    print(f'Date:            {ckpt.get("date", "NOT FOUND")}')

    opt = ckpt.get('optimizer')
    if opt is not None:
        print(f'Optimizer type: {type(opt).__name__ if not isinstance(opt, dict) else opt.get("type","dict")}')
        if isinstance(opt, dict) and "state" in opt:
            print(f'Optimizer state keys: {len(opt["state"])} parameter groups with states')
    else:
        print('Optimizer: None (checkpoint may be stripped)')

    if 'train_args' in ckpt:
        ta = ckpt['train_args']
        print(f'\nTrain args in checkpoint:')
        for k in ['epochs','imgsz','batch','patience','resume','cos_lr']:
            print(f'  {k}: {getattr(ta, k, ta.get(k, "N/A") if isinstance(ta,dict) else "N/A")}')
    elif 'args' in ckpt:
        args = ckpt['args']
        print(f'\nArgs in checkpoint:')
        for k in ['epochs','imgsz','batch','patience','cos_lr']:
            v = getattr(args, k, None) if hasattr(args, k) else args.get(k, "N/A") if isinstance(args, dict) else "N/A"
            print(f'  {k}: {v}')
    print('\nINTEGRITY: OK - checkpoint loaded without errors')
except Exception as e:
    print(f'\nINTEGRITY: FAILED - {e}')
