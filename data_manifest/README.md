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

## D6 training data (Goal 05)

- Training: DanceTrack train1 sequences dancetrack0001, 0002, 0015, 0016, 0020, 0023, 0024, 0027, 0029, 0033, 0037, 0039, 0044, 0045, 0049 (the 15 non-dev train1 sequences), used from 2026-11-06 for D6 training rows, labels (their gt.txt) and θ. Never dev or val.
- Detections cached twice on 2026-11-06 (runs/dets/train1 and runs/dets_check/train1), `sdb.compare_dets`: all 15 MATCH with max_dbox 0.0 and max_dscore 0.0. sha256 of runs/dets/train1/<seq>.npz:

  - dancetrack0001 29848ac44b1e2df3f290e9a0368247ebf5d1646d64b109d4001f97745e4036c5
  - dancetrack0002 7590c2cba39c30f1c2214781f07181de36e1f8d54d9ae69e7560197690d26e67
  - dancetrack0015 f41d5b412e384ae48533e9062d0f8b62a9e206143e4b1e93894b3478531b5100
  - dancetrack0016 512f5519b36f1884e81de33bd3e5620ca5987dde409c91ae7cc6c1658221df68
  - dancetrack0020 851f2135c575c24024e0158fc635bbd27e6efc2a77985cf49c73eb020f76dfe6
  - dancetrack0023 92c6c7f498c81d98d6e9900952393c54b8f2ef96b836bfb91c900c0a45e10c34
  - dancetrack0024 007b8bb0247612000db3c02623722d54f799a1aba81446c07bf40e95f1e045b1
  - dancetrack0027 9d389c2e25cfda76d33f2c1eccf4c93262ecba30d5d391598dd8b893fd011dc4
  - dancetrack0029 6917cdb2c638e2579d595016090d08af67a6a12044c1007ca2c6fdb8be09eb7c
  - dancetrack0033 61410c3403a7428d22f4975cabcdcf2c6e311ac56822368ece8a6abfc3599622
  - dancetrack0037 5d90947c1b38a00c2733ce513ffb910b06af424cd703ab8cc616e24398e173bb
  - dancetrack0039 19b2703815c425db415e62eb0f8833e9b2b7b35f08c2f8bf6c4f75f050f7e4c7
  - dancetrack0044 0647c63f135fa3e55df3dbb278539bde955125e24214f72b997b1f32a8494d60
  - dancetrack0045 f841c0d2acdcd2433aac1965af4e18274000cb27983582b47b4ed7353eba9424
  - dancetrack0049 082523f13ab3d595b5d3e17c8c46c8c1c854ac04b7055f2f9cbedc537ea724c5
