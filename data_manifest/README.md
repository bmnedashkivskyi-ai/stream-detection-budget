# Data and weights (not in git)

| Item | Local path | Source | sha256 | Licence |
|---|---|---|---|---|
| DanceTrack train1.zip (3,606,300,312 B) | data/raw/train1.zip, unpacked to data/dancetrack/train1/ (20 sequences) | https://huggingface.co/datasets/noahcao/dancetrack (resolve/main/train1.zip) | 70a66f10d8d71df94d03059fc4f966cb719e61e8e7136d2886fd6345ed1ff6dd (checked) | Annotations CC BY 4.0; videos and images for non-commercial research only (DanceTrack README, "Agreement") |
| DanceTrack val.zip (4,209,785,614 B) | not downloaded; gate data, unspent | same, resolve/main/val.zip | 90ba30973761ce0b81a9654c11086d87537392475ac8bc666d842e645641277c (expected, LFS) | as above |
| Faster R-CNN R50-FPN v2 COCO weights | /home/consul/.cache/torch/hub/checkpoints/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth | https://download.pytorch.org/models/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth | dd69338a24b8d7381807e247652bdc356325bcbaf1cd3e092e00e0a1a58706bf | torchvision BSD-3-Clause; weights trained on COCO (COCO images under their own Flickr terms) |
| ResNet-18 ImageNet-1K V1 weights (46,830,571 B), appearance embedding | /home/consul/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth | https://download.pytorch.org/models/resnet18-f37072fd.pth (torchvision `ResNet18_Weights.IMAGENET1K_V1`) | f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec | torchvision BSD-3-Clause; weights trained on ImageNet-1K (ImageNet terms of access, non-commercial research) |

Derived, not in git: cached detections `runs/dets/<split>/<seq>.npz`
(sdb/detect.py), tracker output `runs/<experiment>/`.

## Data use

- Dev (iteration, baseline curve): DanceTrack train1 sequences
  dancetrack0006, 0008, 0012, 0032, 0051, drawn with
  `random.Random(20261105).sample(sorted(train1), 5)`. Spent for
  development from 2026-11-05.
- Gate: DanceTrack val (25 sequences). Not downloaded, not scored.

## Python packages added for D6

| Package | Version | Licence | Use |
|---|---|---|---|
| scikit-learn | 1.9.1 | BSD-3-Clause | HistGradientBoostingRegressor, GroupKFold (sdb/policy_train.py) |
| joblib | 1.6.0 (installed with scikit-learn) | BSD-3-Clause | model files under runs/policy/ |
