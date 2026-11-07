# Training the image model in Google Colab (beginner steps)

This trains the retinal image model (EfficientNet-B0 on APTOS 2019). It needs a GPU, so it runs in Colab, not on your laptop.
**Time:** about 10 min setup + download, then 20-40 min training. **Cost:** free Colab GPU is enough.
**Download size:** about 8.6 GB goes to Colab's *temporary* disk (not your Drive, not your laptop).

## Before you start (one time, on kaggle.com)
1. Log in to Kaggle and open https://www.kaggle.com/c/aptos2019-blindness-detection/rules. Click **I Understand and Accept**. Without this the download fails with a 403 error.
2. Kaggle > Settings > API > create a token. Keep the `KGAT_...` text handy. Treat it like a password and never paste it into a file in the project.

## Steps
1. **Upload the project to Drive.** In Google Drive, create a folder `chronic-risk` (in *My Drive*). Upload these from your project folder into it:
   `core/`, `training/`, `config.yaml`, `requirements-colab.txt`. (Do NOT upload `data/`, `models/` or `.venv/`.)
   Also create two empty folders inside it: `models` and `results`.
2. **Open the notebook.** In Drive, open `chronic-risk/training/colab_runner.ipynb` with *Google Colaboratory* (right-click > Open with).
3. **Turn on the GPU.** Colab menu: *Runtime > Change runtime type > T4 GPU > Save*.
4. **Run the cells in order** (click the play button on each, wait for it to finish before the next):
   - Cell 1: allow Drive access when asked.
   - Cell 2: installs packages.
   - Cell 3: paste your Kaggle token when asked.
   - Cells 4-5: downloads and unzips the images (slow, 5-15 min).
   - Cell 6: trains. You will see lines like `[A-head] epoch 1/5 ... val_QWK=...`. Higher QWK is better.
   - Cell 7: lists the output files.
5. **If the session disconnects** during training, reconnect and re-run from cell 1 (cell 4 downloads again; the cache is rebuilt too). Outputs already on Drive are only overwritten when training finishes.
6. **Download the results** from Drive `chronic-risk/` to your laptop's project folder, keeping the same sub-folders:

| Bring back | Put it in |
|---|---|
| `models/image_model.pt` | `models/` |
| `models/image_meta.json` | `models/` |
| `models/aptos_embeddings.npz` | `models/` |
| `results/aptos_metrics.csv` | `results/` |
| `results/aptos_split.csv` | `results/` |
| `results/gradcam_*.png` (5 files) | `results/` |

Then tell Claude Code "image files are back" and Phase 4 (fusion + ablations) can start.

## What the numbers mean
`aptos_metrics.csv` has the best validation QWK and the test QWK / accuracy. QWK (quadratic weighted kappa) measures agreement on DR grades 0-4; 1.0 is perfect. The result is reported as it comes out; there is no tuning to make it look better.

## Troubleshooting
- **403 Forbidden on download:** you did not accept the competition rules (step "Before you start" 1).
- **`train_images.zip` not found:** the notebook falls back to downloading the whole competition and extracting only the train files (it is bigger, so slower).
- **Out of memory on the GPU:** in cell 6 change the last line to `!python training/04_aptos_image.py --batch-size 16`.
- **Slow first epoch:** caching 3,662 resized images happens once; later epochs are faster.
