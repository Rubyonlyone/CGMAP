# CGMAP

This repository implements Cluster-Guided Multi-model Adversarial Perturbation (CGMAP) and the Linking Attack evaluation from *When Face Anonymization Fails on Multiple Images: A Cluster-Based Adversarial Defense Framework*, by Junxian Qiu, Ayong Ye, Guohua Ye, and Jing Chen.

CGMAP clusters reference face embeddings with PCA and DBSCAN. For each ordered batch of faces to anonymize, the method selects the cluster farthest from its mean embedding in the PCA space. It then uses the ensemble's gradients to move the batch toward the selected cluster and away from the original embeddings under a pixel perturbation budget.

## Installation

Use Python 3.10 or newer. The release was checked with Python 3.10, PyTorch 2.6, NumPy 2.2, scikit-learn 1.6.1, and OpenCV 4.12. For a CUDA-specific build, install PyTorch for your platform before installing the remaining requirements. [PyTorch installation](https://pytorch.org/get-started/locally/)

```bash
python -m pip install -r requirements.txt
python -m cgmap.anonymize --help
python -m cgmap.evaluate --help
```

## Inputs

- **Target images** are reference faces used to fit PCA and DBSCAN. Supply at least as many images as `pca_components`. DBSCAN also needs sufficiently dense embeddings to find a cluster.
- **Probe images** are the faces to anonymize. Supply aligned 112 x 112, 8-bit, three-channel crops for both sets. The loader uses BGR channels and `(pixel - 127.5) / 128`.
- **Image lists** are UTF-8 text files containing one path relative to the corresponding image root on each line. Paths may use `/` or `\` as separators. Probe order is preserved. Each consecutive batch shares one target cluster, so place faces that should share a target in the same batch.
- **Model weights** are supplied locally. The generation command uses ResNet152 IR-SE and EfficientNet-B0 checkpoints. The first `--model` is also the clustering model. The supported architectures are `ResNet152`, `EfficientNet`, `MobileFaceNet`, `ResNet50`, `HRNet`, `GhostNet`, and `TF-NAS`. The loader accepts FaceX-Zoo `state_dict` checkpoints with `backbone.` or `module.backbone.` keys and standalone backbone state dictionaries. [FaceX-Zoo model documentation](https://github.com/JDAI-CV/FaceX-Zoo/blob/main/training_mode/README.md)

Use the same relative-path format for the target and probe lists.

```text
subject_a/first_face.jpg
subject_a/second_face.jpg
```

## Run CGMAP

Copy [`experiment.example.json`](experiment.example.json) to `experiment.json`. Replace the named placeholders with JSON numbers from the paper's **Parameter Settings** section for the run you want to reproduce. Remove the quotation marks around each value. Set `pca_seed` to your recorded seed or `null` to leave it unspecified.

| Settings | Where to find them |
| --- | --- |
| `target_batch_size`, `pca_components`, `dbscan_eps`, `dbscan_min_samples` | Feature extraction and target clustering settings |
| `probe_batch_size`, `iterations`, `epsilon`, `step_size` | Perturbation generation settings. `epsilon` is in pixel units and `step_size` is in normalized image units. |

Run this command from the repository directory using your local paths.

```text
python -m cgmap.anonymize --experiment experiment.json --target-dir data/lfw_crops --target-list data/targets.txt --probe-dir data/probes --probe-list data/probes.txt --out-dir results/anonymized --model ResNet152 checkpoints/resnet152_ir_se.pt --model EfficientNet checkpoints/efficientnet_b0.pt
```

Use the manuscript's feature-extraction batch size for paper reproduction. The source script used the probe batch size for feature extraction as well. The optimization uses the source implementation's conversion from pixel units to model coordinates.

`--device auto` selects CUDA when available. Use `--device cpu` to run on CPU. On a GPU with limited memory, reduce `target_batch_size` first. Changing `probe_batch_size` changes the probe grouping and can change the selected clusters.

Outputs keep their relative input paths and extensions by default, matching the original experiment's image-saving convention. JPEG encoding can change the measured pixel difference after saving. For lossless PNG output with an integer pixel bound, pass `--lossless`. A path such as `subject_a/first_face.jpg` then becomes `subject_a/first_face.jpg.png`. Use a fresh output directory for a new run or pass `--overwrite` to replace existing output files.

## Evaluate Linking Attacks

Copy [`evaluation.example.json`](evaluation.example.json) to `evaluation.json`. Replace the placeholders with the feature-extraction batch size and the gallery-rank cutoff `top_k` for the selected evaluation protocol. Enter JSON numbers without quotes. The cutoff determines how many gallery matches contribute to each image's scores. It is independent of the reported Rank-5 metric.

Use the clean gallery split and the corresponding probe list with paths in `subject/image` format. The first directory component provides the subject label. Pass the same probe list used for generation and point `--probe-dir` to the generated images. Add `--probe-lossless` if generation used `--lossless`. Each `--model` uses its own checkpoint and produces one report row. Include the remaining backbones by repeating the option.

```text
python -m cgmap.evaluate --evaluation evaluation.json --gallery-dir data/gallery --gallery-list data/gallery.txt --probe-dir results/anonymized --probe-list data/probes.txt --model ResNet152 checkpoints/resnet152_ir_se.pt --model ResNet50 checkpoints/resnet50_ir.pt --csv-out results/linking.csv
```

The evaluator ranks gallery images by cosine similarity. It combines the per-image rankings for each probe identity using the linearly decreasing weights from the paper. The report contains single-image Rank-1 accuracy, linked Rank-1 and Rank-5 accuracy, Anonymization Success Rate, and Top-5 Exclusion. The last two metrics are the complements of linked Rank-1 and Rank-5 accuracy, respectively. To measure the effect of the number of observed images, run the evaluator with the corresponding probe list for each observation count and the same gallery.

### Inputs for an existing experiment

| CLI option | Input |
| --- | --- |
| `--target-dir`, `--target-list` | Reference image root and list for target clustering |
| Generation `--probe-dir`, `--probe-list` | Aligned probe image root and ordered list for the selected split |
| Evaluation `--gallery-dir`, `--gallery-list` | Clean gallery image root and list for the same split |
| Evaluation `--probe-dir`, `--probe-list` | Anonymized image root and the same ordered probe list |
| Evaluation `--model` | Backbone name and corresponding weight file from the experiment's model bank |

## Repository contents

| Path | Purpose |
| --- | --- |
| `cgmap/anonymize.py` | Anonymization command |
| `cgmap/evaluate.py` | Linking Attack evaluation command |
| `experiment.example.json`, `evaluation.example.json` | Named placeholders for generation and evaluation settings |
| `cgmap/perturbation.py` | Clustering, target selection, and perturbation |
| `cgmap/image_io.py` | Image lists, preprocessing, and output used by both commands |
| `cgmap/models.py` | Backbone construction, checkpoint loading, and device selection |
| `cgmap/linking.py` | Feature extraction, cosine ranking, and Linking Attack metrics |
| `cgmap/backbones/` | Backbone definitions compatible with the research checkpoints |

Reproducing the full tables requires the original dataset splits, weights, evaluation settings, and baseline outputs. This repository supplies the CGMAP generator and the main linking benchmark.

## Citation

```bibtex
@misc{qiu_cgmap,
  title  = {When Face Anonymization Fails on Multiple Images: A Cluster-Based Adversarial Defense Framework},
  author = {Qiu, Junxian and Ye, Ayong and Ye, Guohua and Chen, Jing}
}
```

See [third-party notices](THIRD_PARTY_NOTICES.md) for the backbone attributions and licenses.
