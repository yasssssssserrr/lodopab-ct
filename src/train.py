"""Train the unrolled network. Nothing trains until you run this.

  python src/train.py NAME --passes 1                         stage 1, from the published DRUNet weights
  python src/train.py NAME2 --passes 4 --init results/NAME.pt stage 2, passes added to stage 1

The same command with --resume continues after a stop with the same images, noise and learning rate as without the stop. Files in results/:
NAME.pt (best averaged weights on the validation images), NAME_state.pt (for --resume), NAME.csv (the validation curve).
Measurements are simulated from the images at every step, so no two steps see the same noise.
"""
import argparse
import csv
import ctypes
import json
import math
import os
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

import physics
from data import DRUNET, ROOT, Images, atomic_write
from metrics import NAMES, metrics, score
from model import Unrolled

RESULTS = os.path.join(ROOT, "results")
PREFETCH = 4
KEEP_AWAKE = 0x80000001  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
# settings that may change when a run is resumed; every other one would make it a different run
FREE = {"resume", "minutes", "eval_every", "save_every", "bench", "save_memory"}


def atomic_save(obj, path):
    atomic_write(path, lambda f: torch.save(obj, f))


def need_complete(images, partial):
    if not images.complete and not partial:
        sys.exit(f"{images.split} is not complete ({len(images)} images on disk): run src/data.py fetch {images.split}, or pass --partial")


def lr_at(step, a):
    if step <= a.warmup:
        return a.lr * step / a.warmup
    t = (step - a.warmup) / max(1, a.steps - a.warmup)
    return a.lr_min + 0.5 * (a.lr - a.lr_min) * (1 + math.cos(math.pi * t))


class Batches:
    """Batch number `step`, a function of the seed and the step only. Every epoch visits all images once."""

    def __init__(self, splits, batch, seed, partial=False):
        self.sets = [Images("gt_" + s) for s in splits]
        for s in self.sets:
            need_complete(s, partial)
        self.items = [(k, i) for k, s in enumerate(self.sets) for i in s.index]
        if len(self.items) < batch:
            sys.exit(f"no training images in data/ for {splits}: run src/data.py fetch gt_{splits[0]}")
        self.batch, self.seed, self.order = batch, seed, (None, None)

    def __call__(self, step):
        per_epoch = len(self.items) // self.batch
        epoch, at = divmod(step - 1, per_epoch)
        if self.order[0] != epoch:
            self.order = (epoch, np.random.default_rng([self.seed, epoch]).permutation(len(self.items)))
        chosen = self.order[1][at * self.batch : (at + 1) * self.batch]
        x = np.stack([self.sets[self.items[j][0]][self.items[j][1]] for j in chosen])
        return x, int(np.random.default_rng([self.seed, step, 1]).integers(8))


def to_gpu(x):
    return torch.from_numpy(x.astype(np.float32) / 65535).cuda(non_blocking=True)


class Validation:
    """Evenly spaced validation images, with the organizers' measurement where it is on disk."""

    def __init__(self, count, partial=False):
        gt, obs = Images("gt_validation"), Images("obs_validation")
        need_complete(gt, partial)
        need_complete(obs, partial)
        if not len(gt):
            sys.exit("no validation images: run src/data.py fetch gt_validation")
        self.index = [gt.index[int(i)] for i in np.linspace(0, len(gt) - 1, min(count, len(gt)))]
        self.gt = np.stack([gt[i] for i in self.index])
        there = set(obs.index)
        self.obs = [obs[i] if i in there else None for i in self.index]

    @torch.no_grad()
    def __call__(self, net, dtype, batch=4):
        out = {k: [] for k in NAMES}
        net.eval()
        for b in range(0, len(self.index), batch):
            gt = to_gpu(self.gt[b : b + batch])
            sims = physics.simulate(gt, torch.Generator("cuda").manual_seed(b))
            real = self.obs[b : b + batch]
            counts = torch.stack([s if r is None else torch.from_numpy(r.astype(np.float32)).cuda() for s, r in zip(sims, real)])
            with torch.autocast("cuda", dtype=dtype):
                x = net(counts)
            for k, v in metrics(x.clamp(0, 1), gt).items():
                out[k].append(v)
        net.train()
        return {k: torch.cat(v) for k, v in out.items()}


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name")
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--init", help="weights to start from; default: the published DRUNet weights in every pass")
    ap.add_argument("--splits", nargs="+", default=["train"], choices=["train", "test"], help="images to train on; validation always stays out")
    ap.add_argument("--steps", type=int, default=200000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-min", type=float, default=1e-6)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--ssim-w", type=float, default=20.0, help="dB that a mean SSIM of 1 is worth against PSNR")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-images", type=int, default=256)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--minutes", type=float, default=0, help="stop and save after this time (0: no limit)")
    ap.add_argument("--save-memory", action="store_true", help="recompute the passes in the backward step")
    ap.add_argument("--partial", action="store_true", help="accept splits that are not completely on disk")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--bench", type=int, default=0, help="only time this many steps; writes nothing")
    return ap.parse_args(argv)


def build(a):
    net = Unrolled(a.passes, save_memory=a.save_memory)
    if a.init:
        net.grow_from(torch.load(a.init, map_location="cpu", weights_only=True))
    else:
        if not os.path.exists(DRUNET):
            sys.exit("missing drunet_gray.pth: run src/data.py fetch weights")
        net.load_denoiser(torch.load(DRUNET, map_location="cpu", weights_only=True))
    return net.cuda().train()


def main(argv=None):
    a = parse(argv)
    os.makedirs(RESULTS, exist_ok=True)
    best_path, state_path, csv_path = (os.path.join(RESULTS, a.name + s) for s in (".pt", "_state.pt", ".csv"))
    if not a.resume and not a.bench and any(map(os.path.exists, (best_path, state_path, csv_path))):
        sys.exit(f"results/{a.name}* exists: choose another name, or --resume")

    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = not torch.backends.cudnn.deterministic
    dtype = torch.bfloat16
    batches = Batches(a.splits, a.batch, a.seed, a.partial)
    validate = None if a.bench else Validation(a.val_images, a.partial)
    options = {k: v for k, v in vars(a).items() if k not in FREE}
    # more files on disk would change the order of the images and what the best score means
    settings = {**options, "train_images": len(batches.items), "val_images_used": validate and [[i, o is not None] for i, o in zip(validate.index, validate.obs)]}
    net = build(a)
    ema = {k: v.detach().clone() for k, v in net.state_dict().items()}
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=1e-5)
    start, evaluated, best, spent = 0, -1, -math.inf, 0.0
    if a.resume and os.path.exists(state_path):
        st = torch.load(state_path, map_location="cpu", weights_only=True)
        changed = [k for k, v in settings.items() if st["settings"].get(k) != v]
        if changed:
            sys.exit(f"cannot resume, settings changed: {', '.join(changed)}")
        net.load_state_dict(st["net"])
        opt.load_state_dict(st["opt"])
        ema = {k: v.cuda().to(memory_format=torch.channels_last) if v.dim() == 4 else v.cuda() for k, v in st["ema"].items()}
        start, evaluated, best, spent = st["step"], st["evaluated"], st["best"], st["spent"]
        del st
    elif a.resume:
        sys.exit(f"nothing to resume: {state_path} is missing")

    end = start + a.bench if a.bench else a.steps
    average = None if a.bench else Unrolled(a.passes).cuda()
    print(f"{a.name}: {sum(p.numel() for p in net.parameters()):,} weights, {len(batches.items)} images, steps {start} -> {end}, {json.dumps(options)}", flush=True)
    if os.name == "nt" and not a.bench:
        ctypes.windll.kernel32.SetThreadExecutionState(KEEP_AWAKE)

    def save(step):
        atomic_save({"settings": settings, "step": step, "evaluated": evaluated, "best": best, "spent": spent + time.time() - t0,
                     "net": net.state_dict(), "opt": opt.state_dict(), "ema": ema}, state_path)

    def evaluate(step):
        average.load_state_dict(ema)
        m = validate(average, dtype)
        value = score(m, a.ssim_w).mean().item()
        row = {"step": step, "hours": round((spent + time.time() - t0) / 3600, 3), **{k: round(v.mean().item(), 5) for k, v in m.items()}, "score": round(value, 5)}
        print("validation", row, flush=True)
        new = not os.path.exists(csv_path)
        try:
            with open(csv_path, "a", newline="") as f:
                w = csv.DictWriter(f, row)
                if new:
                    w.writeheader()
                w.writerow(row)
        except OSError as e:  # open in Excel: not worth a training run, and the line above is in the log
            print(f"could not write {csv_path}: {e}", flush=True)
        if value > best:
            atomic_save({k: v.cpu() for k, v in ema.items()}, best_path)
        return step, max(best, value)

    def save_and_evaluate(step):
        nonlocal evaluated, best
        save(step)  # a crash during the evaluation loses neither this step nor the evaluation: --resume makes up for it
        evaluated, best = evaluate(step)
        save(step)

    def evaluation_due(step):
        return step % a.eval_every == 0 or step == a.steps

    t0 = t_log = time.time()
    seen, skipped = [], 0
    torch.cuda.reset_peak_memory_stats()
    if not a.bench and evaluated != start and evaluation_due(start):
        save_and_evaluate(start)
    with ThreadPoolExecutor(1) as pool:
        ahead = deque(pool.submit(batches, s) for s in range(start + 1, min(end, start + PREFETCH) + 1))
        for step in range(start + 1, end + 1):
            x, k = ahead.popleft().result()
            if step + PREFETCH <= end:
                ahead.append(pool.submit(batches, step + PREFETCH))
            gt = physics.transform(to_gpu(x), k).contiguous()
            counts = physics.simulate(gt, torch.Generator("cuda").manual_seed(a.seed * 1_000_003 + step))
            with torch.autocast("cuda", dtype=dtype):
                out = net(counts)
            loss = -score(metrics(out, gt), a.ssim_w).mean()
            for g in opt.param_groups:
                g["lr"] = lr_at(step, a)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if torch.isfinite(torch.nn.utils.clip_grad_norm_(net.parameters(), a.clip)):
                opt.step()
                with torch.no_grad():
                    torch._foreach_lerp_(list(ema.values()), list(net.state_dict().values()), 1 - min(a.ema, (1 + step) / (10 + step)))
            else:  # one such step would turn every weight into NaN
                skipped += 1
                print(f"step {step}: skipped, the gradient is not finite", flush=True)
                if skipped > 100:
                    sys.exit("stopped: more than 100 steps with a gradient that is not finite")
            seen.append(loss.detach())
            if step % 100 == 0 or step == end:
                per = (time.time() - t_log) / len(seen)
                print(f"step {step} loss {torch.stack(seen).mean().item():.3f} lr {lr_at(step, a):.2e} {per:.3f} s/step, "
                      f"{(a.steps - step) * per / 3600:.1f} h left, {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
                seen, t_log = [], time.time()
            if a.bench:
                continue
            stop = a.minutes and time.time() - t0 > a.minutes * 60
            if evaluation_due(step):
                save_and_evaluate(step)
            elif step % a.save_every == 0 or stop:
                save(step)
            if stop:
                print(f"time is up after step {step}; --resume continues", flush=True)
                break
    if a.bench:
        per = (time.time() - t0) / a.bench
        print(f"bench: {per:.3f} s/step, {per / a.batch:.3f} s/image, epoch of 35820 images {per / a.batch * 35820 / 3600:.1f} h")


if __name__ == "__main__":
    main()
