"""Train every model reported in the paper in sequence (skips checkpoints that already exist).
Seed-0 models for all methods and ablations; seeds 1 and 2 for LaMa, SG-LaMa and SG-LaMa-P, where the seed-1
runs are continued to 20,000 iterations for the convergence check."""
import os, sys, time, argparse, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
JOBS = [  # (model, tag, iters, ext_iters, seed)
    ('gated', 'gated', 10000, 0, 0),
    ('aot', 'aot', 10000, 0, 0),
    ('mat', 'mat', 10000, 0, 0),
    ('ddpm', 'ddpm', 10000, 0, 0),
    ('lama', 'lama', 10000, 0, 0),
    ('lama_ns', 'lama_ns', 10000, 0, 0),
    ('aot_ns', 'aot_ns', 10000, 0, 0),
    ('ours', 'ours', 10000, 0, 0),
    ('ours_noloss', 'ours_noloss', 10000, 0, 0),
    ('ours_noprior', 'ours_noprior', 10000, 0, 0),
    ('ours_nogate', 'ours_nogate', 10000, 0, 0),
    ('ours_nostruct', 'ours_nostruct', 10000, 0, 0),
    ('ours_gradonly', 'ours_gradonly', 10000, 0, 0),
    ('ours_fflonly', 'ours_fflonly', 10000, 0, 0),
    ('lama', 'lama_s1', 10000, 10000, 1),
    ('ours', 'ours_s1', 10000, 10000, 1),
    ('ours_noloss', 'ours_noloss_s1', 10000, 10000, 1),
    ('lama', 'lama_s2', 10000, 0, 2),
    ('ours', 'ours_s2', 10000, 0, 2),
    ('ours_noloss', 'ours_noloss_s2', 10000, 0, 2),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data_dir', default='data')
    ap.add_argument('--runs_dir', default='runs')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--only', default='', help='comma-separated tags to run (default: all)')
    a = ap.parse_args()
    only = set(filter(None, a.only.split(',')))
    for i, (model, tag, iters, ext, seed) in enumerate(JOBS, 1):
        if only and tag not in only:
            continue
        ckpt = os.path.join(a.runs_dir, f'{tag}_20k_G.pt' if ext else f'{tag}_G.pt')
        if os.path.exists(ckpt):
            print(f'[{i}/{len(JOBS)}] skip {tag} (exists)', flush=True)
            continue
        t0 = time.time()
        print(f'[{i}/{len(JOBS)}] train {tag}: model={model} iters={iters}+{ext} seed={seed}', flush=True)
        rc = subprocess.call([sys.executable, os.path.join(HERE, 'train.py'), '--model', model, '--tag', tag,
                              '--iters', str(iters), '--ext_iters', str(ext), '--seed', str(seed),
                              '--workers', str(a.workers), '--data_dir', a.data_dir, '--runs_dir', a.runs_dir])
        print(f'[{i}/{len(JOBS)}] {tag} rc={rc} {(time.time() - t0) / 60:.1f} min', flush=True)
        if rc != 0:
            sys.exit(rc)


if __name__ == '__main__':
    main()
