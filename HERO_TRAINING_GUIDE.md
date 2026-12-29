# Overwatch Hero RVC v2 (Applio) — Studio Singing Model Playbook

End-to-end standard operating procedure distilled from **Widowmaker**, **Kiriko**, and **Hudson** (`e:\Datasets\ow-rvc-pipeline`, local venv `e:\Datasets\curator\`).

---

## Completed Hero Benchmark Ledger

| Hero | Curated Duration | Reels | F0 Range (Median) | Pretrained | Best Checkpoint | `loss_avg_50/g/mel` | Batch / Epochs |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **Widowmaker** | ~18 min | 48kHz | Female alto/mezzo | `TITAN` (`48kHz`) | Best in 200–300e | `15.88` | `8` / `300` |
| **Kiriko** | ~13 min | 48kHz | Female mezzo/soprano | `TITAN` (`48kHz`) | Best in 160–240e | `14.69` | `6` / `260` |
| **Hudson** | `18.24 min` (`425` clips) | `31` × 48kHz | `89.5 Hz (F2)` – **`164.5 Hz (E3)`** – `645.0 Hz (E5)` | `TITAN` (`48kHz`) | **`220e`** (`280e` runner-up `16.69`) | **`16.66`** | `8` / `300` |

---

## Stage 1 — Local GPU Curation (`e:\Datasets\curator\`)

> **Python Rule:** System Python is `3.15.3`. **Always** run curation commands inside `e:\Datasets\curator\` via `uv run python ...` (isolated Python `3.12` CUDA venv).

### Step 1.0 — Read-Only Pre-Flight Audit (ALWAYS DO FIRST)
Before running `triage.py` on `e:\Datasets\<Hero>`, inspect (read-only):
1. **Single-hero verification:** Confirm OWLib hex asset IDs (`0000000XXXXX.0B2`) form one tight contiguous block and `HeroSelect` / `HeroChange` / `Voicelines` / `Ultimate` match `<Hero>` only.
2. **Directory layout:** Check whether `<Hero>/Default/<Category>/` exists or if it's a **flat single-skin layout** (`<Hero>/<Category>/[<Subcategory>/]`). `triage.py` now auto-detects flat layouts automatically (`flat_layout=True`).
3. **Vocal register → HPF cutoff:**
   - **Female / high voice:** `--hpf-hz 70` (default)
   - **Male / low voice:** `--hpf-hz 55` (preserves low chest fundamentals down to `F2 ~89 Hz`)
4. **Raw totals:** File count, total duration, sample rates (`48000 Hz` expected), mono vs. stereo count, and any long monologues or `Karaoke` singing clips.

### Step 1.1 — GPU Triage & Post-Triage Recalibration
```powershell
Push-Location 'e:\Datasets\curator'
uv run python triage.py --hero <Hero> --input "e:\Datasets\<Hero>" --work "e:\Datasets\_work\<Hero>" --hpf-hz <70_or_55>
uv run python recalibrate.py --work "e:\Datasets\_work\<Hero>"
Pop-Location
```

> **CRITICAL — Omnic / Raspy / Stylized Voice UTMOS Calibration:**
> `UTMOS22` is trained on clean human read-speech. On Omnic, gravelly, or stylized voices (like Hudson), `UTMOS22` scores clean studio dialogue ~1.0–1.5 points lower than usual and the default `--utmos-reject 2.2` will falsely reject hundreds of clean lines *before* RoFormer dereverb!
> - **Rule:** Always inspect `manifest.csv` `utmos` percentiles (`p10`, `median`, `p90`) after triage. If `low_utmos_quality` rejects clean `MatchTalk`/`Voicelines` clips, re-run with hero-calibrated cutoffs (e.g., `--utmos-reject 1.20 --utmos-review 1.38` and `recalibrate.py --default-utmos-review 1.38 --default-ecapa-review 0.45`).

### Step 1.2 — Local Browser Review
```powershell
Push-Location 'e:\Datasets\curator'
$env:PYTHONUNBUFFERED='1'
uv run python review_server.py --work "e:\Datasets\_work\<Hero>"
Pop-Location
```
- Shortcuts: `Space` (play/pause), `K` (keep), `D` (drop), Dry/Wet toggle. Auto-saves to `decisions.json`.
- Setting `PYTHONUNBUFFERED=1` ensures the auto-picked `http://127.0.0.1:<PORT>/` URL prints immediately.

### Step 1.3 — Pack Curated WAV Reels & Report
```powershell
Push-Location 'e:\Datasets\curator'
uv run python pack.py --hero <Hero> --work "e:\Datasets\_work\<Hero>" --out "e:\Datasets\_out"
Pop-Location
```
- Outputs `e:\Datasets\_out\<Hero>_curated.zip` + `e:\Datasets\_out\<Hero>\curation_report.md` (`-18 LUFS`, `-1 dBTP`, `~38s` reels, `300ms` gaps, `parselmouth` F0 range with `pitch_floor=55.0`).
- **Never commit** `.ogg`, `.wav`, `.zip`, or `.pth` files to GitHub.

---

## Stage 2 — Google Colab Training (`colab/<Hero>-Train.ipynb`)

### Step 2.0 — Notebook Template & Preset Rules
- Clone **`colab/Hudson-Train.ipynb`** (`db28128` or newer) as the template for `colab/<Hero>-Train.ipynb` — it includes every verified Applio fix:
  - Auto-detects upstream Applio's moved training script: **`backend/architectures/rvc/train.py`** (with fallback to `rvc/train/train.py`).
  - `MPLBACKEND=Agg` and `PYTHONUNBUFFERED=1` in all subprocess `env`s.
  - Direct `subprocess.Popen` streaming of `train.py` (never `core.py train`, which hides iterations via `run_quiet()`).
  - `save_only_latest=True`, `save_every_weights=True` (auto-saves `55 MB` `.pth` every 20 epochs), `cache_data_in_gpu=True`.
  - Auto-archives any pre-existing `.pth`/`.index` in `MyDrive/ApplioBackup/<Hero>/` before exporting, plus `sync`.
- Commit & push to `captainpiratez/ow-rvc-pipeline`, then open Colab via the **commit-SHA URL**:
  `https://colab.research.google.com/github/captainpiratez/ow-rvc-pipeline/blob/<COMMIT_SHA>/colab/<Hero>-Train.ipynb`
- Upload `<Hero>_curated.zip` to `MyDrive/ApplioDatasets/curated/<Hero>_curated.zip`.

### Hyperparameter Guide (Based on Curated Duration)
| Curated Duration | `BATCH_SIZE` | `TOTAL_EPOCHS` | `SAVE_EVERY_EPOCH` | Default Pretrained |
| :---: | :---: | :---: | :---: | :---: |
| `10–14 min` | `6` | `260` | `20` | `TITAN` (`48kHz`) |
| `15–22 min` | `8` | `300` | `20` | `TITAN` (`48kHz`) |

- **GPU:** Prefer **A100 (40 GB)** (~12–15 min/run). If A100 is unavailable, **L4 (24 GB)** works cleanly with `batch_size=8` + `cache_data_in_gpu=True` (~22–23s/epoch, ~1h 50m for 300 epochs, lower compute-unit burn/hr).
- **Verified Pretraineds:**
  - `TITAN` (`48kHz`): `blaise-tk/TITAN` → `models/medium/48k/pretrained/G-f048k-TITAN-Medium.pth` & `D-f048k-TITAN-Medium.pth`
  - `RIN_E3` (`40kHz` — **must use `SAMPLE_RATE=40000`**): `MUSTAR/RIN_E3` → `RIN_E3_G.pth` & `RIN_E3_D.pth`
  - `KLM43_X3` (`48kHz`): `Politrees/RVC_resources` → `pretrained/v2/48k/KLM/G_KLM43_X3_48k.pth` & `D_KLM43_X3_48k.pth`
- **Execution Order:** Run **Cell 4 (TensorBoard) BEFORE Cell 5**.

### Step 2.1 — Live 20-Minute Monitoring via Colab Terminal (`>_`)
Open Colab's built-in **Terminal (`>_` icon in the bottom-left bar)** — it runs independently of the Jupyter kernel so it never interrupts Cell 5:
```bash
/content/Applio/.venv/bin/python -c "from tensorboard.backend.event_processing.event_accumulator import EventAccumulator; ea = EventAccumulator('/content/Applio/logs/<RUN_NAME>/eval', size_guidance={'scalars': 0}); ea.Reload(); [print(f'{k}: step={ea.Scalars(k)[-1].step} val={ea.Scalars(k)[-1].value:.4f}') for k in ['loss_avg_50/g/mel','loss_avg_50/g/total','loss_avg_50/g/kl','loss_avg_50/d/adv','loss/g/mel','loss/d/adv'] if k in ea.Tags().get('scalars',[])]" && ls -lh /content/Applio/logs/<RUN_NAME>/*.pth
```

### Step 2.2 — Per-20-Epoch Checkpoint Selection & Full Backup
When epoch 300 completes, print the full per-20-epoch table (replace `<STEPS_PER_EPOCH>` with your run's batches/epoch):
```bash
/content/Applio/.venv/bin/python -c "from tensorboard.backend.event_processing.event_accumulator import EventAccumulator; ea = EventAccumulator('/content/Applio/logs/<RUN_NAME>/eval', size_guidance={'scalars': 0}); ea.Reload(); keys=['loss_avg_50/g/mel','loss_avg_50/g/total','loss_avg_50/g/kl','loss_avg_50/d/adv']; data={k: ea.Scalars(k) for k in keys if k in ea.Tags().get('scalars',[])}; [print(f'e={ep:3d} | ' + ' | '.join(f'{k.split(\"/\")[-1]}={min(data[k], key=lambda x: abs(x.step - ep*<STEPS_PER_EPOCH>)).value:.4f}' for k in keys if k in data)) for ep in range(120, 301, 20)]"
```
- Pick the checkpoint with the **lowest `loss_avg_50/g/mel` + `g/total`** (and healthy `g/kl` / `d/adv`), optionally A/B auditioning the top 2–3 in Cell 6.
- Back up **everything** (`*.pth`, `*.index`, `G_`/`D_`, `config.json`, `eval/`) to `MyDrive/ApplioDatasets/checkpoints/<RUN_NAME>/`.
- Export winning `<Hero>.pth` + `<Hero>.index` to `MyDrive/ApplioBackup/<Hero>/` (archiving any old files first), run `sync`, verify with `ls -lh`, and finish with **Runtime → Disconnect and delete runtime**.
