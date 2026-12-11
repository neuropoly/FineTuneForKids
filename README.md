# FineTuneForKids

## Fine-Tune, Don't Reuse: Adapting Adult Brain MRI Autoencoders to Children Aged 1–7

Code, model weights and preprocessing for the MIDL paper
**"Fine-Tune, Don't Reuse: Adapting Adult Brain MRI Autoencoders to Children Aged 1–7, Validated on External and Clinical Cohorts."**

Brain MRI models trained on adults are increasingly reused in children, but early childhood (1–7 years) is rarely covered by training data. We compare three ways of obtaining a latent autoencoder for T1-weighted MRI of children aged 12–84 months:

| Strategy | Description |
|---|---|
| **Scratch** | Trained only on pediatric data |
| **Fine-tuned** | Adult-pretrained autoencoder (MONAI Brain LDM, UK Biobank), fine-tuned on children |
| **Adult as is** | Adult-pretrained autoencoder, no adaptation |

We also test two cohort-invariance strategies (input augmentation, cohort adversary) and check invariance with an independent linear probe on frozen latents.

<p align="center">
  <img src="figs/methods_figure.png" alt="Study design" width="100%">
</p>

*Study design.* **(a)** Five internal cohorts, split by participant into training, validation and test sets, and four external cohorts from other sites. **(b)** Preprocessing, released as a BIDS-compatible pipeline ([brainprep](https://github.com/Andjelaaaa/brainprep)). **(c)** Nine autoencoders: from scratch or fine-tuned from an adult model, each with or without input augmentation and a cohort adversary, plus the adult model used as is. **(d)** Evaluation; tags show the data each analysis uses.


**Main findings**
- Fine-tuning an adult-pretrained autoencoder gives the best reconstructions and anatomy (mean Dice 0.88–0.89 vs 0.84–0.85 from scratch), and holds on external cohorts and at all ages. The adult model used as is fails.
- Change between visits is preserved for large compartments (cortical grey matter, white matter, ventricles) but not for small structures.
- In clinical cohorts, children with mTBI (mild traumatic brain injury) are reconstructed as faithfully as controls, and fine-tuned reconstructions keep their smaller putamen whereas the adult model used as is does not preserve it.
- Neither augmentation nor a cohort adversary removes cohort information. The adversary never beats a frequency-only classifier during training, yet its own head, trained on the frozen latents, recovers the cohort, and a linear probe does so at 0.68–0.81 balanced accuracy (chance 0.20). A stronger adversary hides the cohort only from its own head, at a large cost in fidelity.
- Augmentation makes the latent robust to the simulated artefacts it was trained on (resolution, blurring), at a cost in fidelity, but not to real cohort differences.
- The latents separate mTBI from controls barely better than cohort and scanner indicators alone.
  
## Installation

```bash
git clone https://github.com/Andjelaaaa/FineTuneForKids.git
cd FineTuneForKids
conda create -n finetuneforkids python=3.10 -y
conda activate finetuneforkids
pip install -e .
```

## Data

We use 1,422 T1-weighted scans from nine cohorts: five public cohorts (695 children) for training and internal testing, and four held-out-site cohorts (148 children), three of which include children with mTBI. The public cohorts are available via OSF and NIMH whereas the mTBI clinical cohorts are private datasets for now.

### Preprocessing

Raw T1-weighted scans are preprocessed with our BIDS-compatible pipeline, [**brainprep**](https://github.com/Andjelaaaa/brainprep). See its README for installation and the steps it runs. Run it on your BIDS dataset first, then build the CSV files this repository reads

## Pretrained weights

All eight pediatric autoencoders are trained on the five public cohorts. They are attached to the [v1.0 release](https://github.com/neuropoly/FineTuneForKids/releases/tag/v1.0) of this repository (about 50 MB each, `autoencoder-best-loss.pth`: the checkpoint with the lowest validation loss), with `SHA256SUMS.txt` to check the downloads.
 
| Name | Initialisation | Invariance strategy | File |
|---|---|---|---|
| `baseline_pre` | Adult (MONAI) | none | `baseline_pre.tar.gz` |
| `aug_pre` | Adult (MONAI) | input augmentation | `aug_pre.tar.gz` |
| `adv_pre` | Adult (MONAI) | cohort adversary | `adv_pre.tar.gz` |
| `aug_adv_pre` | Adult (MONAI) | augmentation + adversary | `aug_adv_pre.tar.gz` |
| `baseline_scratch` | Random | none | `baseline_scratch.tar.gz` |
| `aug_scratch` | Random | input augmentation | `aug_scratch.tar.gz` |
| `adv_scratch` | Random | cohort adversary | `adv_scratch.tar.gz` |
| `aug_adv_scratch` | Random | augmentation + adversary | `aug_adv_scratch.tar.gz` |
 
```bash
mkdir -p weights && cd weights
URL=https://github.com/neuropoly/FineTuneForKids/releases/download/v1.0
for m in baseline_pre aug_pre adv_pre aug_adv_pre baseline_scratch aug_scratch adv_scratch aug_adv_scratch; do
  wget -q "$URL/$m.tar.gz"
done
wget -q "$URL/SHA256SUMS.txt"
sha256sum -c SHA256SUMS.txt && for f in *.tar.gz; do tar -xzf "$f"; done
cd ..
```
 
This gives `weights/<name>/` folders that can be passed directly to the evaluation script:
 
```bash
python scripts/evaluate/eval_autoencoder.py \
  --dataset_csv data/datasets_splits_eval.csv --out_dir outputs/eval \
  --runs baseline_pre=weights/baseline_pre aug_pre=weights/aug_pre \
         adv_pre=weights/adv_pre aug_adv_pre=weights/aug_adv_pre \
         baseline_scratch=weights/baseline_scratch aug_scratch=weights/aug_scratch \
         adv_scratch=weights/adv_scratch aug_adv_scratch=weights/aug_adv_scratch \
         frozen_pretrained=weights/adult_autoencoder.pth
```

The adult starting point ("adult as is", and the initialisation for fine-tuning) is the autoencoder of the MONAI Generative Models brain latent diffusion model (Pinaya et al., 2022), trained on 31,740 adult T1-weighted MRIs from the UK Biobank. Download the checkpoint listed in its [`large_files.yml`](https://github.com/Project-MONAI/GenerativeModels/blob/main/model-zoo/models/brain_image_synthesis_latent_diffusion_model/large_files.yml):
 
```bash
pip install gdown
mkdir -p weights
gdown 1CZHwxHJWybOsDavipD0EorDPOo_mzNeX -O weights/adult_autoencoder.pth
```
 
(Google Drive file ID taken from MONAI's `large_files.yml`, entry `models/autoencoder.pth`. If `gdown` fails, open `https://drive.google.com/uc?export=download&id=1CZHwxHJWybOsDavipD0EorDPOo_mzNeX` in a browser and save the file as `weights/adult_autoencoder.pth`.)

## Reproducing the paper

| Paper section | Script |
|---|---|
| Training (scratch / fine-tune / augmentation / adversary) | `scripts/train/train_autoencoder*.py` |
| Reconstruction fidelity | `scripts/evaluate/eval_autoencoder.py` |
| Anatomy (Dice, Hausdorff between input and reconstruction segmentations) | `scripts/evaluate/dice_recon.py`, `hausdorff_recon.py` |
| External cohorts | `scripts/evaluate/inspect_external_recon_per_fold.py` |
| mTBI volumes (putamen) | `scripts/analyze/tbi_volumes.py` |
| Cohort and mTBI linear probes | `scripts/analyze/tbi_group_probe.py` |
| Stability to simulated artefacts | `scripts/analyze/augment_sensitivity.py` |
| Figures | `scripts/analyze/plot_*.py`, `scripts/evaluate/plot_latents_paper.py` |

Example commands are in `scripts/examples/`.

## Citation
To be added when available.
<!-- ```bibtex
@inproceedings{<key>2026finetune,
  title     = {Fine-Tune, Don't Reuse: Adapting Adult Brain MRI Autoencoders to Children Aged 1--7, Validated on External and Clinical Cohorts},
  author    = {...},
  booktitle = {},
  year      = {2026}
}
``` -->

## Acknowledgments

This work builds on [**BrLP**](https://github.com/LemuelPuglisi/BrLP) (Puglisi et al., *Enhancing Spatiotemporal Disease Progression Models via Latent Diffusion and Prior Knowledge*, MICCAI 2024), whose code structure we adapted, and on [**MONAI**](https://monai.io/) (Cardoso et al., *MONAI: An open-source framework for deep learning in healthcare*, 2022) and [**MONAI Generative Models**](https://github.com/Project-MONAI/GenerativeModels) (Pinaya et al., 2023). The adult-pretrained autoencoder we fine-tune comes from the MONAI model zoo's brain latent diffusion model (Pinaya et al., *Brain Imaging Generation with Latent Diffusion Models*, DGM4MICCAI 2022), trained on UK Biobank data. We thank their authors for making their code and weights available.
