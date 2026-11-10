# Data and weights (not in git)

| Item | Local path | Source | sha256 | Licence |
|---|---|---|---|---|
| DanceTrack train1.zip (3,606,300,312 B) | data/raw/train1.zip, unpacked to data/dancetrack/train1/ (20 sequences) | https://huggingface.co/datasets/noahcao/dancetrack (resolve/main/train1.zip) | 70a66f10d8d71df94d03059fc4f966cb719e61e8e7136d2886fd6345ed1ff6dd (checked) | Annotations CC BY 4.0; videos and images for non-commercial research only (DanceTrack README, "Agreement") |
| DanceTrack val.zip (4,209,785,614 B) | data/raw/val.zip, unpacked to data/dancetrack/val/ (25 sequences); downloaded 2026-11-06 for G-0015 only (Ledger Ruling "D7 attempt 02 pinned for G-0015 on DanceTrack val") | same, resolve/main/val.zip | 90ba30973761ce0b81a9654c11086d87537392475ac8bc666d842e645641277c (checked) | as above |
| Faster R-CNN R50-FPN v2 COCO weights | /home/consul/.cache/torch/hub/checkpoints/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth | https://download.pytorch.org/models/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth | dd69338a24b8d7381807e247652bdc356325bcbaf1cd3e092e00e0a1a58706bf | torchvision BSD-3-Clause; weights trained on COCO (COCO images under their own Flickr terms) |
| ResNet-18 ImageNet-1K V1 weights (46,830,571 B), appearance embedding | /home/consul/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth | https://download.pytorch.org/models/resnet18-f37072fd.pth (torchvision `ResNet18_Weights.IMAGENET1K_V1`) | f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec | torchvision BSD-3-Clause; weights trained on ImageNet-1K (ImageNet terms of access, non-commercial research) |

Derived, not in git: cached detections `runs/dets/<split>/<seq>.npz`
(sdb/detect.py), tracker output `runs/<experiment>/`.

## Data use

- Dev (iteration, baseline curve): DanceTrack train1 sequences
  dancetrack0006, 0008, 0012, 0032, 0051, drawn with
  `random.Random(20261105).sample(sorted(train1), 5)`. Spent for
  development from 2026-11-05.
- Gate: DanceTrack val (25 sequences). Downloaded 2026-11-06; used only for the G-0015 run (D7 pinned config).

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

## Val detections (G-0015)

- Cached twice on 2026-11-06 (runs/dets/val, runs/dets_check/val); `sdb.compare_dets`: all 25 MATCH with max_dbox 0.0 and max_dscore 0.0. sha256 of runs/dets/val/<seq>.npz:

  - dancetrack0004 454304afc1254ac8b03368914a0f8e15054aa75ad1d324a8fe0d4afb9fcd957f
  - dancetrack0005 0cbdffa63c2f3fe94e83c95fc33c8b08a9e2e368bb98af41ed1b3eb774dd06e4
  - dancetrack0007 c621552e4209c05b87d28aa4ad0e0ded8d23827022b840346ee4721d3b59e816
  - dancetrack0010 2d377b6acca63db4a8ad3653828c6e4602f7dcca4d71cc239f657522a7afc2e2
  - dancetrack0014 abf0bdfbb7ae10d51901413dc51e866112d1696379a4483e69f6bbde28d99785
  - dancetrack0018 064f188f7fbab384ae45d6f28fdf9c15379d14b172ff34863767ba24a7c5b1f9
  - dancetrack0019 538e79408bc0c035307a8df111aedb52876152955685084f7818d83968affa7e
  - dancetrack0025 b188a01be592bd4df6eb3ef0fbbc3b947c13616fe37d075b8de02a72fc567167
  - dancetrack0026 4a6f520e7b3b9e74a985cb03219e4ec50b57fa7019a4c232ee8a73dc7a79905c
  - dancetrack0030 3f533f276699adb7fe5541e44a24ef5db2f631b273ddb24993ba64963b1f0843
  - dancetrack0034 6d8ccbd92cfbdfbf2e26f3a107274d30a9e4cf52f5f44b9afe3d8fc6a6b8ce74
  - dancetrack0035 f32e53332d880d230085f3ef6eb9bdf9a878cd4aa21087e2af73dbfee3bb2147
  - dancetrack0041 19ed66fcf25fb2dab750e3a1132f97c14a1f41231b9be8ecd663c77d2773e47f
  - dancetrack0043 2a73cf0e934a85f31d1d748d76cb576afd97a8e7b4c41784ce7d9672c3f3c173
  - dancetrack0047 52234ed1a649f1199c8acf4f8cd5cd297f74b25ec750784fafab01e2256a2677
  - dancetrack0058 80e016a5a632c443247993c9d41490cc94fbde92973c68b7ee5fab905fbf4dd7
  - dancetrack0063 5b2c239e54c23be43c7a8b9a2759d26390d62d2ab89d48b390e66f81da75cb77
  - dancetrack0065 c7147e64552d85ca673e1dfd46eaa993cf13d15cf71b84007e810adc6c3039e0
  - dancetrack0073 ea04277ac62ea0557f8f967b6203a0db94170a38e062cddfbe82786e337b761d
  - dancetrack0077 8fd0b1a924865a82112fb1a9bb512281fbeaae8b43949ff232fc52ca1d106779
  - dancetrack0079 3443f3ad1be09cb8f916c63c1996ace24a4864560a6a5933ca55d3ae6cac7e14
  - dancetrack0081 b2910db9ddcacb61f6bc9d4d514b8180e06ccbb9062e3a284931be3d83ba7a35
  - dancetrack0090 871919c531923cb74a8ac7b91e2dc5fda5d4a11d34eed1d990cc9bf4865e9a28
  - dancetrack0094 af029198abece72808631331e87f1b45294edb260a828e7349546183e170be18
  - dancetrack0097 eb4ceb2308c64d24161ff88e4982455fde315b9272d310120e82fa47d6348521

## RAFT-small flow carrier (D8)

- Code: torchvision `torchvision.models.optical_flow.raft_small` (BSD-3-Clause). Weights: `Raft_Small_Weights.DEFAULT` = `raft_small_C_T_V2-01064c6d.pth` (torchvision-released; trained on FlyingChairs + FlyingThings3D; weights distributed by torchvision, see its model documentation for the licence terms of the training data), downloaded by torchvision to `~/.cache/torch/hub/checkpoints/`.
- sha256 of the weights file: `01064c6dba73b0fc9fc8edf772248560a00a3acfd62ac6677e9eeebad9680e27`.
- Flow caches: `runs/flow/<split>/s<scale>_u<updates>/<seq>.npy` (float16, gitignored) with `<seq>.timing.json`; repeat computation in `runs/flow_check/` (`sdb.flow compare`, tolerance 0.01 px). Cache checksums are recorded here once computed.
- Smoke (2026-11-07, 40-frame clip of dancetrack0001, scale 0.5, 12 updates, not a gate input): A == B, max abs diff 0.0; median 26.8 ms/pair; peak GPU memory 216 MiB.
- train1 cache `runs/flow/train1/s0.5_u12/` (20 dev sequences, 21,699 frame pairs, 2026-11-09, code @ 48f4553): passes A and B identical (max abs diff 0.0 on every sequence); wall 38 min 42 s for both passes; mean 39.0 ms per pair (A; B 38.7), first pair of each sequence includes warm-up. sha256 of the A files:
  - dancetrack0001 8449eea6ad65b9620bbc708eadc0a82b606b1186e09b59df0ba758a33d957160
  - dancetrack0002 97ff930893bdd0ca5c8f727e62b8358d223e563123c0cbcbdda9fc8c8faa210c
  - dancetrack0006 f52b6ba14433acdf905aa0c1c0a6b4994357f78b2ab163bc04bcd496c8cf0eac
  - dancetrack0008 7cf20e3f1cc7fd9a1602fdf40f0ca4ca72ef5c7d2ff28dd2e177f48388500180
  - dancetrack0012 778634e9553e18507d02bb42f03021f0e0baca8a891e5c497ebdd29f87439bf4
  - dancetrack0015 40226b71d16cfaa7c77c6b1e1d977c8824d07a7c55f1476440e14698e5b41cba
  - dancetrack0016 4d26c39798f5982bcb71c694f68537da5787abf93973edba1c9e4f0fcbe7df9c
  - dancetrack0020 9eccfea7b97d329925109d50307a53cfa3e3d71cc1518693be3c48f0d323b36b
  - dancetrack0023 b1b90eccfa5342991d12b6ef0ace040ab0feb0e2c7bce0fd35c730a35fea6a6a
  - dancetrack0024 cec3cf9500cf36ab60a9415d6d030b3f282e11c1a7e74a9f0471fd9c16a01615
  - dancetrack0027 cc25c7d611321e92b6f363857598098524d03f7dc36e3b4c0a8515243812d206
  - dancetrack0029 3ed06787df185e34a95708684a72b820a882a0f4664b21c615c79c5a892d8ea1
  - dancetrack0032 61ed256a1226423b4f3e0f43c0f79e723cdde246af5ea6df0043d6479392a558
  - dancetrack0033 a16418eaf98571727dbbc03818d25f9325a7eca16b238ab751a106e9e02e0001
  - dancetrack0037 37af38d457ecb168700ed81efce441635f1362b3de48aecc4559d92b69ef443f
  - dancetrack0039 0c91ab8bc4ba4c6f1e1326248f6aacfca5c5e8bb0124e952fb9bbe920cddfb73
  - dancetrack0044 f882a092febc9444c99325daebbdc44aba5788770c049ca894158d0f282f2894
  - dancetrack0045 12ee6490c9ad75aed60c6925d161275165941b7dcad7917cea92fd1f66786def
  - dancetrack0049 cfeee2503d626a1e34f4581e2fa56090ad35072153c61888f28fece99ac5d3a9
  - dancetrack0051 1171c3b9de3831d858b8b552a5e28247671cd4de34c703538ccb70e74466f937
- 2026-11-09: both train1 flow caches (`runs/flow/`, `runs/flow_check/`, 76 GB) deleted at the owner's request after D8 closed; recompute with `scripts/d8_flow.sh train1 <20 seqs>` and check against the checksums above.

## Light detector carrier (D9)

- Code: torchvision `fasterrcnn_mobilenet_v3_large_fpn` (BSD-3-Clause), weights `FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1` = `fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth` (COCO-trained, distributed by torchvision), sha256 `fb6a3cc702b1df54c18a44b26708cd083614211062d0c36d2ca7bf9270df3533`.
- train1 cache `runs/dets_light/train1/` (20 dev sequences, gitignored; repeat in `runs/dets_light/train1_check/`), 2026-11-09, code @ 6cebd4a: A == B, max_dbox 0.0 and max_dscore 0.0 on every sequence; wall 10 min 38 s for both passes. Mean ms per frame excluding frame 1 (batch 1, RTX 4070 Ti): light 11.67, R50 cache (runs/dets/train1) 45.59; exploratory timing. sha256 of the A files:
  - dancetrack0001 2a145e09a8943776dafe9c8bb76717f9c3fd6a8c16eb8dd665dbeb590290f4dc
  - dancetrack0002 cb79ab94a05d0e12cef45167ef889fd08d82d22b08fe16e5170fdb7958f4137a
  - dancetrack0006 139a95fd7da5b21fa45f9a730609c8119888c794474afe361ad7505278484580
  - dancetrack0008 bfe7d75b954b65978a3190ddd53261a417e4a4ab03e91d0ca8781cc61526d088
  - dancetrack0012 fd5e455409061039e51497e6f9ba5bce8c55947a6798685751803366e3c42bc7
  - dancetrack0015 c550814c3c00bf01900e4b695846b62e132ebe047e808f5e08bd3111cfdaabac
  - dancetrack0016 3e1e0a19c6b701ba109e62852112face45c48f6597f252913c819f66cf650bd2
  - dancetrack0020 1c48dd5cb47d6a9c30d5e63bd6e16610bd1c6041942033a236093a6fe91bb020
  - dancetrack0023 01fa9541aa3ba59620da092adc7961948c036e081dbcff3a994aaeb8cb2d12dc
  - dancetrack0024 5ee6a10f837289855e773b8e97435bae2a7644c89495fa7957f14703fc192665
  - dancetrack0027 1a4454b7e0dca75f58cd552b7c7abe7bd5037e54fac49e5e4d95de554775119f
  - dancetrack0029 c7cd8189beb60276f2c0cd73f8cf37a21d41838ed7c4bfc4d599f1655458bcee
  - dancetrack0032 5e4d32d3326238be392df22149f2baa89a72e502df3a647d5f52880d3950688a
  - dancetrack0033 0f52d3b2a782f835802b78e20b2c7896cbdbbd1623c7c96eb95abc43ab5b3175
  - dancetrack0037 0d978a07a28bc9ac98274950e1fda777ae94cdf05b289c94b5dec3653cd9ee44
  - dancetrack0039 0192f045928b3d82affbfc8d92b9fdb98fbfad8bf7769562e7ac31dd6ca4e40e
  - dancetrack0044 cf9870542b970b636d44f31d154a48181eae1005a478f1b5be0ae35d8249d137
  - dancetrack0045 153e26f0c5a2e8c9b00f5d7023eb6d185dafeb154591ad8e85c921a0de6cd1e1
  - dancetrack0049 c1a3175156cd3e5ad7d88efc3f943a0db4709ef41b146d119ca42c7f924bb4a8
  - dancetrack0051 5f86cd21be3490c05bb33ccdb2af1acfac40389f84d3ddd808c7ccc1d7bc82b8
- val cache `runs/dets_light/val/` (25 val sequences; repeat in `runs/dets_light/val_check/`), 2026-11-09, code @ 4991476, after the pin Ruling: A == B within compare_dets tolerances on every sequence; wall 12 min 25 s for both passes. sha256 of the A files:
  - dancetrack0004 2e7fd02d09d24a3f3e9cadf995d157acea829c44f6344a86c49e3840af573865
  - dancetrack0005 287b99e160ff4a89ea1a9f2e2b9970fa10dd1a30ab4f65421db8a5bb4a8326e4
  - dancetrack0007 4c56b2ffad3b64fc8164577e5e63fd740ad5ca3c797c36ef1c471a17c044f6eb
  - dancetrack0010 60c1df9fe4ddfc8a0884446024973ea41bffd8c96d29e3653e048c57b0d70593
  - dancetrack0014 3d4134d0a4e582acc22eff5df02b78609eea11160b7192395a0640d446d79924
  - dancetrack0018 c526c4b66d7e0cd89e8d2e19e7da6d1f38261ce9b7bfaa274b69b2b2dce8290c
  - dancetrack0019 c953c5eebd968d03861df009f79c4aa629869824d17861db7292340b42e0ae87
  - dancetrack0025 a6a308ddc5d25f1e0a1879c3a159f926ff285dbe7bc2b3a3a1d25f623f8087f0
  - dancetrack0026 e348a4108e3e23671dcfd8c94ddd52f818315d629e8d39429de7d11bc0263a1f
  - dancetrack0030 15fb26946ead92f177412f395e4823115703d850778ed86015b2b145e5e52a72
  - dancetrack0034 35a2cf66c5c9944f628b7d0730df4abf0abffe27b88e84aea234755a63e42145
  - dancetrack0035 26a71aadbdd1c7e3d9ddc4bec5d7a02c45f3f7f3a75e121735c73669e3cd1f4f
  - dancetrack0041 5d891ca9384a8015127a25111b60a116e8efeeab18477d7b2a7ffa08b0b42ad3
  - dancetrack0043 53a6ffc03d2bd864a4e07892fc3602648c93a53bb4a9be7ba84dc6469a603062
  - dancetrack0047 2a37551af091707276da3f77aaa98dae6d4a4cd254b5a5fffe1f204db988532b
  - dancetrack0058 0aed7695446c7df66b999a0a8003a015e7102e479cb895de114b17a9464991b8
  - dancetrack0063 7f3fbfa0133f68592ca4ef2d8ef2e235ee3ddd554c41fd8fa3f359b5613e9b1b
  - dancetrack0065 b8db4658ba2d23da77fafc70d172c9ed8bcc31c9490d69f1f354061758dd1f07
  - dancetrack0073 4784a4ce818427870e5b7432ab43e5e4770592ab591c2a8aecbd54caa609f4d0
  - dancetrack0077 88e16c9a309a80837e6bfdfa08f329e7663a819122fc4eb3500bad3c0195eb9f
  - dancetrack0079 df8820046e1a854bb817d3e6d02141ac0cdf7ff61fa53d01bfb23ec2ca2d6878
  - dancetrack0081 858fba9b2764a47da28ecac4ccfe9c9d03cb2cffc846232cb61da1632e2bf25f
  - dancetrack0090 f838c8aaebb494df4c0f7edb8aa3cf93b853b9ee64f86902eb9b58ffbbfd424e
  - dancetrack0094 7a07b9138d30b3fde07af7af2b5d3c6b7e52a904cd59c2abf4322837547cc71c
  - dancetrack0097 099b20f1b0792f4cb8a46a64b63708a75e2da9c5a249f354707108e19c2b6203
- Review archive (Goal 06): `runs/archive/goal06_review_2026-11-10.tar.gz`, 848,879,431 bytes, sha256 `38dacad034a19e47686a35960f38593eb896e0bf63b88a58ccbda094b57d83ae`; contents in research/review/goal-06-review-data.md.

## SportsMOT (Goal 07)

- Source: Hugging Face mirror `MCG-NJU/SportsMOT` (official authors' organisation), revision `1b0b418ea611a8e934f1e773313e719e4fa1265e`, files `dataset/train.tar` (6,703,191,552 bytes, sha256 `dc8edc8126bcb66611e768679f618a14880510944dc0e07959c00c0c14722341`) and `dataset/val.tar` (6,592,876,544 bytes, sha256 `35f1c585297426a2ec104f645c6bf8684e7e856c536775b167fe3f2ffd388ac3`), both verified against the LFS oids on 2026-11-10. Licence: CC BY-NC 4.0 (non-commercial research use). Paper: Cui et al., ICCV 2023, arXiv 2304.05170.
- Kept: the tars in `data/sportsmot/_download/` (gitignored); extracted with macOS `._*` entries excluded into `data/sportsmot/train/` (45 sequences, 28,574 frames) and `data/sportsmot/val/` (45 sequences, 26,970 frames); 1280×720, 25 fps, MOTChallenge layout (`img1/`, `gt/gt.txt`, `seqinfo.ini`).
- Val is gate data for Goal 07: no detector cache, run or look at its labels before a direction's gate is committed and its proxy is met. Only the train labels were looked at (format check).
