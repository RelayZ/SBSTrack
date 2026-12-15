<h1 align="center">SBSTrack</h1>

<p align="center">
  <b>Spatially Balanced Supervision via Quality-Aware Positive Selection for Visual Tracking</b>
  <br>
  <i>AAAI 2027</i>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.21353"><img src="https://img.shields.io/badge/arXiv-2612.21353-b31b1b.svg?logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://drive.google.com/drive/folders/1mA023s_gwc_3BW0L-ebnoHgSogIu1U5k"><img src="https://img.shields.io/badge/Models-Google%20Drive-4285F4.svg?logo=googledrive&logoColor=white" alt="Models"></a>
  <a href="https://drive.google.com/drive/folders/1nfHPKV5xpht1jv-xuvwAY04Ps2CneHHC"><img src="https://img.shields.io/badge/Tracking%20Results-Google%20Drive-34A853.svg?logo=googledrive&logoColor=white" alt="Tracking Results"></a>
</p>

<p align="center">
  <a href="#sparkles-highlights">Highlights</a> •
  <a href="#hammer_and_wrench-installation">Installation</a> •
  <a href="#file_folder-data-preparation">Data</a> •
  <a href="#rocket-training">Training</a> •
  <a href="#bar_chart-evaluation">Evaluation</a> •
  <a href="#floppy_disk-tracking-results">Results</a> •
  <a href="#scroll-citation">Citation</a>
</p>

<p align="center">
  <img src="assets/framework.png" alt="SBSTrack framework" width="100%">
</p>

![-----------------------------------------------------](https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png)

## :sparkles: Highlights

SBSTrack supervises box regression at a quality-aware set of positive locations instead of a single one.

- **Diversified spatial supervision (DSS)** decodes a box candidate at every search location.
- **Adaptive quality gating (AQG)** keeps the candidates whose decoded boxes overlap the target well.
- **Hard region reweighting (HRR)** focuses the regression loss on the hardest of them.

AQG and HRR act only on the training loss. Two models are released: SBSTrack-T256 (`sbstrack_t256`) and SBSTrack-B256 (`sbstrack_b256`).

![-----------------------------------------------------](https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png)

## :hammer_and_wrench: Installation

```bash
conda create -n sbstrack python=3.10 -y
conda activate sbstrack
# Install PyTorch for your CUDA version from https://pytorch.org (tested: 2.10.0 + CUDA 13.0), then
pip install -r requirements.txt
```

> [!NOTE]
> The language branch uses OpenAI CLIP (ViT-L/14). `clip.load` downloads it to `~/.cache/clip` the first time a model is built.

![-----------------------------------------------------](https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png)

## :file_folder: Data Preparation

```bash
python tracking/create_default_local_file.py --workspace_dir . --data_dir ./data --save_dir ./output
```

This writes `lib/train/admin/local.py` and `lib/test/evaluation/local.py`; edit them if your data lives elsewhere.

<details>
<summary>Default layout under <code>./data</code></summary>

```
data/
├── lasot/                     # LaSOT (training and test)
├── lasot_extension_subset/    # LaSOT_ext
├── got10k/train/              # GOT-10k training set
├── trackingnet/               # TRAIN_0 ... TRAIN_11, TEST
├── coco/                      # COCO 2017
├── vasttrack/
├── tnl2k/{train,test}/
├── uav/                       # UAV123
├── depthtrack/train/
├── lasher/{trainingset,testingset}/
├── visevent/{train,test}/
└── RGB-T234/
```

</details>

![-----------------------------------------------------](https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png)

## :rocket: Training

Training starts from the Fast-iTPN checkpoints used by SUTrack ([SUTrack (Google Drive)](https://drive.google.com/drive/folders/1Ut0qrM5mwIw4Qhu-sOnzm2QCAOE7cTYH?usp=sharing)). Put them in `pretrained/itpn/` as `fast_itpn_tiny_1600e_1k.pt` and `fast_itpn_base_clipl_e1600.pt`.

> [!TIP]
> Evaluation does not need the Fast-iTPN checkpoints.

```bash
# two GPUs, as in the paper
python tracking/train.py --script sbstrack --config sbstrack_t256 --save_dir ./output --mode multiple --nproc_per_node 2
python tracking/train.py --script sbstrack --config sbstrack_b256 --save_dir ./output --mode multiple --nproc_per_node 2
```

- `TRAIN.BATCH_SIZE` in the configs is per GPU (160 / 80 for T / B).
- The training mixture is LaSOT, GOT-10k (VOT-excluded split), COCO, TrackingNet, VastTrack, TNL2K, DepthTrack, VisEvent, and LasHeR with ratios 4:4:4:4:4:4:2:2:2.
- Checkpoints are written to `output/checkpoints/train/sbstrack/<config>/SBSTrack_ep0100.pth.tar`.

![-----------------------------------------------------](https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png)

## :bar_chart: Evaluation

Download the [models](https://drive.google.com/drive/folders/1mA023s_gwc_3BW0L-ebnoHgSogIu1U5k) (`SBSTrack_T256.pth`, `SBSTrack_B256.pth`) into `weights/`, then run a benchmark by name:

```bash
python tracking/test.py sbstrack sbstrack_b256 --dataset_name lasot --threads 4 --num_gpus 2
```

- Benchmark names: `lasot`, `lasot_extension_subset`, `trackingnet`, `tnl2k`, `uav`, `lasher`, `rgbt234`, `visevent`.
- Add `--checkpoint path/to/file.pth` to evaluate another checkpoint.
- Existing result files are not overwritten, so give each checkpoint its own `--runid N` (results go to `<config>_epNNN`; pass the same `--runid` to the scoring scripts) or delete the old results first.

```bash
# RGB benchmarks: AUC / normalized precision / precision
python tracking/analysis_results.py sbstrack sbstrack_b256 --dataset_name lasot lasot_extension_subset tnl2k uav

# RGB-T and RGB-E benchmarks: official toolkit metrics (RGBT234 MSR/MPR, LasHeR and VisEvent SR/PR)
python tracking/eval_rgbx.py sbstrack sbstrack_b256 --dataset_name rgbt234

# TrackingNet: pack the results for the evaluation server
python lib/test/utils/transform_trackingnet.py --tracker_name sbstrack --cfg_name sbstrack_b256
```

Parameters and MACs (without the frozen CLIP text encoder):

```bash
python tracking/profile_model_complexity.py --config sbstrack_b256 --disable-text
```

![-----------------------------------------------------](https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png)

## :floppy_disk: Tracking Results

The tracking results of the released models (one `.txt` per video) are available [here](https://drive.google.com/drive/folders/1nfHPKV5xpht1jv-xuvwAY04Ps2CneHHC). Unzip them into `output/test/tracking_results/sbstrack/<config>/` and score them with the commands above.

![-----------------------------------------------------](https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png)

## :open_file_folder: Repository Structure

```
SBSTrack/
├── experiments/sbstrack/   # T256 / B256 configs: training recipe + per-benchmark inference settings
├── lib/
│   ├── models/sbstrack/    # Fast-iTPN encoder, CLIP text branch, box head
│   ├── train/              # data pipeline, trainer, actor
│   ├── test/               # tracker and benchmark loaders
│   └── utils/              # SBS objective (sbs_criterion.py), box operations
├── tracking/               # train / test / analysis entry points
├── pretrained/             # Fast-iTPN encoders (training only)
└── weights/                # released SBSTrack checkpoints
```

![-----------------------------------------------------](https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png)

## :pray: Acknowledgments

This code is built on [SUTrack](https://github.com/chenxin-dlut/SUTrack). The point-set box head follows [RepPoints](https://github.com/microsoft/RepPoints) and [RPT](https://github.com/zhanght021/RPT), with the implementation adapted from [MMDetection](https://github.com/open-mmlab/mmdetection). We also use [Fast-iTPN](https://github.com/sunsmarterjie/iTPN) encoders and [CLIP](https://github.com/openai/CLIP).

![-----------------------------------------------------](https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png)

## :scroll: Citation

If you find SBSTrack useful in your research, please consider citing:

```bibtex
@article{zeng2026sbstrack,
  title   = {Spatially Balanced Supervision via Quality-Aware Positive Selection for Visual Tracking},
  author  = {Zeng, Guotian and Huang, Yuqing and Li, Xin and Wu, Si and Xu, Yong},
  journal = {arXiv preprint arXiv:2612.21353},
  year    = {2026}
}
```
