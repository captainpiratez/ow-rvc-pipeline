# ow-rvc-pipeline

End-to-end **Overwatch `.ogg` Dataset Curation + Applio RVC v2 Singing Model Training Pipeline** for **Widowmaker** and **Kiriko** (and any hero extracted via `overtools/OWLib` `DataTool.exe extract-hero-voice`).

Designed as a zero-friction training companion to `AI-Cover-Engine.ipynb` (`IAHispano/Applio`, `uv` Python 3.12 venv, `48kHz` `HiFi-GAN`, `RMVPE`, `ContentVec`).

---

## Colab Training Notebooks (A100 3-Way Pretrained Bake-Off)

| Hero | Colab Notebook | Tuned Preset |
| :--- | :--- | :--- |
| **Widowmaker** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/captainpiratez/ow-rvc-pipeline/blob/main/colab/Widowmaker-Train.ipynb) | `300` epochs (save every `20`), `batch_size=8`, `protect=0.40`, `index_rate=0.70`, `volume_envelope=0.78` |
| **Kiriko** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/captainpiratez/ow-rvc-pipeline/blob/main/colab/Kiriko-Train.ipynb) | `260` epochs (save every `20`), `batch_size=8`, `protect=0.33`, `index_rate=0.72`, `volume_envelope=0.80` |
| **Hudson** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/captainpiratez/ow-rvc-pipeline/blob/main/colab/Hudson-Train.ipynb) | `300` epochs (save every `20`), `batch_size=8`, `TITAN` 48kHz default, `protect=0.35`, `index_rate=0.72`, `volume_envelope=0.80` |

Each notebook supports a **3-way 48kHz HiFi-GAN pretrained bake-off** inside a single A100 session (~10 min per run):
1. **`RIN_E3`** (`MUSTAR/RIN_E3`) — Ultra-crisp English diction & bright upper register.
2. **`TITAN`** (`blaise-tk/TITAN`) — Expressive, balanced warmth & smooth pitch stability.
3. **`KLM_v7s`** (`Politrees/RVC_resources`) — Clean voice prior & silky highs with minimal bleed.

Each run trains under `<Hero>_<PRETRAINED>` so runs never overwrite each other; Cell 6 auditions checkpoints across all runs side-by-side on an unseen dry singing stem, and Cell 7 exports the winning weights cleanly renamed to `<Hero>.pth` + `<Hero>.index` in `MyDrive/ApplioBackup/<Hero>/`.

---

## Stage 1 — Local GPU Dataset Curation (`curator/`)

Runs locally on an NVIDIA GPU (tested on RTX 2070 SUPER 8 GB VRAM) in an isolated `uv` Python 3.12 environment:

1. **Gate 1 — Deterministic Metadata & Subtitle Filter:** Drops combat grunts/screams/death/breath categories, parenthetical non-verbals (`(beat)`, `(dying sounds)`), and 1-word interjections, while keeping `(French)`/`(Japanese)` lines and protecting `Karaoke` singing clips.
2. **Gate 2 — DSP & Silero VAD v5:** Decodes to `48kHz` mono, removes DC offset, applies a `70 Hz` high-pass filter, rejects clipped/silent files, and trims dead silence with `100 ms` breath padding.
3. **Gate 3 — Neural Identity & Cleanliness:** Runs `SpeechBrain ECAPA-TDNN` (auto-anchored on `Default`-skin dialogue) + `UTMOS22` to quarantine modulated skin filters (`Amaterasu`, `Medusa`, etc.), radio filters, and noisy SFX.
4. **Gate 4 — Studio Dry-Vocal Dereverb:** Batch-processes audio through `MelBand-RoFormer Less Aggressive` (`dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt`) with a reverb energy-delta guard.
5. **Quick Browser Review + Packing:** Reviews only the questionable clips via a local keyboard-driven browser UI (`Space`/`K`/`D`), then deduplicates takes, normalizes to `-18 LUFS / -1 dBTP`, computes F0 pitch stats, and packs `~38s` `48kHz` WAV reels into `<Hero>_curated.zip`.

### Quickstart (Windows PowerShell)

```powershell
cd curator
uv sync --python 3.12

# 1. Automated 4-gate GPU triage + dereverb
uv run python triage.py --hero Widowmaker --input "e:\Datasets\Widowmaker" --work "e:\Datasets\_work\Widowmaker"
uv run python recalibrate.py --work "e:\Datasets\_work\Widowmaker"

# 2. Optional quick manual review of questionable clips in browser
uv run python review_server.py --work "e:\Datasets\_work\Widowmaker"

# 3. Normalize, deduplicate, and pack ready-to-upload .zip
uv run python pack.py --hero Widowmaker --work "e:\Datasets\_work\Widowmaker" --out "e:\Datasets\_out"
```

Upload `_out/<Hero>_curated.zip` to Google Drive at `MyDrive/ApplioDatasets/curated/`, then open the hero's Colab notebook above!
