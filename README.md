# SG-LaMa: structure-guided Fourier inpainting with a PDE prior

Code for the paper

> Jingkun Qi, Ying Chen. *Structure-guided Fourier inpainting with a PDE prior for restoring Chinese Buddhist woodblock prints.* Submitted to *npj Heritage Science*.

SG-LaMa restores missing regions (wormholes, cracks, flaking, torn margins) in grayscale scans of Chinese Buddhist woodblock prints. It extends the LaMa fast-Fourier-convolution inpainter with three changes:

1. **PDE prior.** Holes are first filled by Navier-Stokes inpainting with reflected (Neumann) borders, so no hidden pixel leaks into the prior. The network predicts a bounded residual on top of this fill.
2. **Structure guidance.** A carved-line head predicts an ink map at 1/8 resolution and modulates the decoder through SPADE normalisation.
3. **Radial spectral gating.** Each Fourier unit reweights its spectrum with a learned radial gate that depends on the hole ratio.

SG-LaMa is trained with an additional Sobel-gradient loss and a focal frequency loss. **SG-LaMa-P** is the same network trained without these two losses. It favours perceptual quality and line continuity over PSNR.

## Contents

```
sglama/                 Python package
  models.py             LaMa, SG-LaMa, SG-LaMa-P, ablations, Gated U-Net, AOT-GAN, MAT-style transformer,
                        conditional diffusion (DDIM), PatchGAN discriminator; build(name) for any CONFIGS key
  masks.py              mask generators: thin and thick strokes, boxes, woodblock-damage simulator
  pde.py                leak-free Navier-Stokes / Telea inpainting with Neumann borders
  metrics.py            PSNR, hole PSNR, SSIM, L1, GMSD, Edge-F1, skeleton F1, Ink-IoU, FID, KID, Set R metrics
  data.py               random training and validation crops
  inference.py          model loading, batched inference, single-image restoration of any size
scripts/
  download_backbones.py ImageNet backbones for the perceptual loss, LPIPS and FID/KID
  prepare_data.py       page sampling, volume-level split, page arrays
  make_testsets.py      synthetic test sets A-D
  build_real_testset.py Set R (48 crops with genuine damage)
  validate_simulator.py compares simulated and real damage masks (Wasserstein-1 on shape descriptors)
  train.py              trains one model
  train_all.py          trains every model in the paper
  evaluate.py           evaluates all methods on Sets A-D and R and measures complexity
  prep_ocr_strips.py    verified text-column strips for the character legibility study
  eval_ocr_legibility.py  character recognition rate and false-character rate after restoration
  analysis.py           collects all results into results/all_tables.json
  restore.py            restores one image with a trained model
```

## Installation

Tested with Python 3.11, PyTorch 2.11 (CUDA 12.8) and an 8 GB RTX 5060 Laptop GPU on Windows 11.

```bash
git clone <this repository> SG-LaMa
cd SG-LaMa
# Install the PyTorch build for your CUDA version first, see https://pytorch.org/get-started/locally/
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python scripts/download_backbones.py
```

Training and the complexity benchmark need a CUDA GPU. Inference with `scripts/restore.py` also runs on the CPU.

## Pretrained weights

The release page has `SG-LaMa_weights_v1.0.zip` with the three main checkpoints (each trained for 10,000 iterations with seed 0):

| File | Model key (`--model`) | Method in the paper |
|---|---|---|
| `ours_G.pt` | `ours` | SG-LaMa |
| `ours_noloss_G.pt` | `ours_noloss` | SG-LaMa-P |
| `lama_G.pt` | `lama` | LaMa baseline |

Unzip the archive in the repository root. This creates `weights/`. SHA-256 checksums are in `weights/SHA256SUMS.txt`.

## Restoring your own images

```bash
python scripts/restore.py --image page.png --mask mask.png --ckpt weights/ours_G.pt --model ours --out restored.png
```

The image is read as grayscale. The mask must have the same size, with nonzero pixels marking the missing regions. Images of any size are accepted. They are reflect-padded to a multiple of 8 and cropped back. Known pixels are copied unchanged into the output. The models were trained at the scale of the prepared pages (794 x 1122 pixels per page). Rescale other scans so that stroke widths are similar.

From Python:

```python
from sglama.inference import load_model, restore
G = load_model('ours', 'weights/ours_G.pt', device='cuda')
out = restore(G, img_u8, mask, device='cuda')   # uint8 (H, W) in, uint8 (H, W) out
```

## Data

The experiments use scans of the *Complete Collection of Chinese Buddhist Woodblock Prints* (中国佛教版画全集). The scans are under the publisher's copyright, so this repository contains no images, test sets or masks. With your own copy, place each volume in a folder whose name contains `第<N>卷` and run the pipeline below. All sampling is seeded, so the synthetic test sets are reproduced from the same scans (see the notes below for Set R and for library versions).

- Split by volume: test volumes 3, 12, 19, 26, 33, 40; validation volumes 15, 37; the rest for training.
- 110 random pages per volume, grayscale, 1/4 scale (794 x 1122).
- Set A: 600 crops of 256 x 256 (150 per mask family: thin, thick, box, damage).
- Set B: 200 crops of 512 x 512. Set C: 200 crops of 512 x 512 from 1/2-scale pages.
- Set D: 300 crops of 256 x 256 with box or damage masks covering 30-60% of the crop.
- Set R: 48 crops with genuine wormholes, cracks, flaking and torn edges (12 each).

**Set R crack crops.** `scripts/build_real_testset.py` reproduces the 36 wormhole, flaking and torn-edge crops of the paper exactly. It does not reproduce the 12 crack crops. For the paper, the crack candidates found by this script were refined in a further step: each crop was re-centred on the detected crack line and the crack was masked as a thin horizontal band. The code of that refinement step was not kept. Running the script therefore gives 12 different crack crops, and Set R results will differ from the paper in that category.

## Reproducing the paper

```bash
python scripts/prepare_data.py --scan_dir /path/to/scans --data_dir data
python scripts/make_testsets.py --data_dir data
python scripts/build_real_testset.py --data_dir data --vis_dir results
python scripts/validate_simulator.py --data_dir data --out_dir results

python scripts/train_all.py --data_dir data --runs_dir runs          # 20 training runs
python scripts/evaluate.py --data_dir data --runs_dir runs --out_dir results
python scripts/prep_ocr_strips.py --data_dir data --results_dir results
python scripts/eval_ocr_legibility.py --data_dir data --results_dir results
python scripts/analysis.py --results_dir results --runs_dir runs
```

To train a single model, run for example `python scripts/train.py --model ours --seed 0`. To evaluate only the released weights, run `python scripts/evaluate.py --runs_dir weights --methods ns,lama,ours,ours_noloss`. To run only the complexity benchmark, add `--skip_synthetic --skip_real`.

Training settings: 256 x 256 crops, batch size 8, 10,000 iterations, Adam (generator learning rate 1e-3, discriminator 1e-4), 500-iteration warm-up and cosine decay, bf16 mixed precision. Seeds 1 and 2 are trained for LaMa, SG-LaMa and SG-LaMa-P. The seed-1 runs continue to 20,000 iterations for the convergence check.

### Model keys

| Key | Method |
|---|---|
| `ours` | SG-LaMa |
| `ours_noloss` | SG-LaMa-P (no gradient or focal frequency loss) |
| `ours_noprior`, `ours_nogate`, `ours_nostruct` | ablations without the PDE prior, the spectral gate, or the structure branch |
| `ours_gradonly`, `ours_fflonly` | only one of the two extra losses |
| `lama`, `lama_ns` | LaMa, and LaMa with the PDE prior |
| `aot`, `aot_ns` | AOT-GAN, and AOT-GAN with the PDE prior |
| `gated` | Gated-convolution U-Net (DeepFill v2 style) |
| `mat` | MAT-style mask-aware transformer |
| `ddpm` | conditional diffusion model, 25-step DDIM sampling |

Classical baselines (`telea`, `ns`, `biharmonic`) are evaluated without training.

### Note on AOT-GAN

Trained as published, AOT-GAN collapsed to a constant output at learning rates of both 1e-3 and 1e-4. The implementation here makes two changes, which are reported in the paper: the output layer is initialised near zero, and the gate uses the normalised form `sigmoid(5 * (2 * (g - mean) / std - 1))`.

### Numerical reproducibility

The paper's experiments ran with earlier releases of OpenCV and NumPy than those listed in `requirements.txt`; the exact earlier versions were not recorded. We re-evaluated the released checkpoints on the paper's own test sets with the versions in `requirements.txt`:

- Sets A, C and D: mean PSNR within 0.03 dB of the paper, Edge-F1 and Ink-IoU within 0.001, SSIM and LPIPS within 0.0001, KID within 0.07.
- Set R: stroke continuation rate within 0.15 percentage points, paper-tone shift within 0.02, KID within 0.05.
- Set B: NS, SG-LaMa and SG-LaMa-P are 0.28-0.31 dB higher in mean PSNR (Edge-F1 and Ink-IoU about 0.005 higher). The whole difference comes from one crop (index 138), where the hole starts one pixel from the left edge. The earlier OpenCV release filled it with a dark wedge; the current one fills it with paper tone. LaMa, which does not use the NS prior, is unchanged.
- Character legibility study: 519 verified strips with 1,881 occluded characters (paper: 522 and 1,904); recognition rates per occlusion bin within 0.9 percentage points and false-character rates within 0.25 percentage points of the paper.
- Simulator validation (`validate_simulator.py`): identical.
- Parameters and GFLOPs: identical. Latencies depend on the GPU, driver and system load.

Regenerating Sets A-D with the current OpenCV gives identical crops; the masks of 14 of the 1,300 crops differ by at most 10 pixels.

Retraining gives slightly different numbers, because cuDNN autotuning and bf16 arithmetic are not bit-exact across GPUs and driver versions. The three-seed results in the paper show the size of this variation.

## Citation

```bibtex
@article{qi_sglama,
  author  = {Qi, Jingkun and Chen, Ying},
  title   = {Structure-guided Fourier inpainting with a {PDE} prior for restoring Chinese Buddhist woodblock prints},
  journal = {npj Heritage Science},
  note    = {Submitted}
}
```

## License

The code is released under the MIT License (see `LICENSE`). The pretrained weights are released under the same terms. The scans used for training remain under the copyright of their publisher.
