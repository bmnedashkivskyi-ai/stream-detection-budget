# Data and weights (not in git)

| Item | Local path | Source | sha256 | Licence |
|---|---|---|---|---|
| DanceTrack train1.zip (3,606,300,312 B) | data/raw/train1.zip, unpacked to data/dancetrack/train1/ (20 sequences) | https://huggingface.co/datasets/noahcao/dancetrack (resolve/main/train1.zip) | 70a66f10d8d71df94d03059fc4f966cb719e61e8e7136d2886fd6345ed1ff6dd (checked) | Annotations CC BY 4.0; videos and images for non-commercial research only (DanceTrack README, "Agreement") |
| DanceTrack val.zip (4,209,785,614 B) | data/raw/val.zip, unpacked to data/dancetrack/val/ (25 sequences); downloaded 2026-11-06 for G-0015 only (Ledger Ruling "D7 attempt 02 pinned for G-0015 on DanceTrack val") | same, resolve/main/val.zip | 90ba30973761ce0b81a9654c11086d87537392475ac8bc666d842e645641277c (checked) | as above |
| DanceTrack train2.zip (3,299,320,948 B) | data/raw/train2.zip, unpacked to data/dancetrack/train2/ (20 sequences); downloaded 2026-12-02 for G-0047 and G-0048 only (Goal 14, D20) | same, resolve/main/train2.zip | f676e8c6ac2a2d7566f1702d588311eafd4c90cc5416bb70f36a192d1e365af4 (checked) | as above |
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
- SportsMOT train caches (D10, 2026-11-10, code @ 306b223): expensive `runs/dets/sportsmot_train/` and light `runs/dets_light/sportsmot_train/` (45 sequences each; repeats in `*_check/`), A == B within compare_dets tolerances on all 90 sequence files; wall 1 h 07 min 45 s for all four passes. Mean ms per frame excluding frame 1 (batch 1, RTX 4070 Ti; exploratory timing): light 12.05, R50 61.77. sha256 of the A files:
  - v_-6Os86HzwCs_c001.npz 910f2cbcfe2b229a271ba67acf7e3e25949def5c2caf3010df8538fdf120f756
  - v_-6Os86HzwCs_c003.npz 7d5e036d636e7fbe49d9273f9ccdbfb586dc52ecc61b4b5487be04b9e5a3dc03
  - v_-6Os86HzwCs_c007.npz cf8c9afedd3644cf538efd65c26b958e4894c88cba5e2f597304c354d499eede
  - v_-6Os86HzwCs_c009.npz 908234d3e9430441de28dfbf0b2a6cad3dbda775f9445eea50c0153a98daef0f
  - v_1LwtoLPw2TU_c006.npz 4d036a30834e4b98e63ff294b91a64bc9f2f2b064936e89dc7d0858a036e649c
  - v_1LwtoLPw2TU_c012.npz e0fc69da69547b5611af69c31b747c04dd6fbbfc92d19dc4a9c0d8867f281477
  - v_1LwtoLPw2TU_c014.npz da15d4f1fa734bca8b4220bac42ebd37f51a3db49c3d8af7d68277056df8c199
  - v_1LwtoLPw2TU_c016.npz 365011aa77eceb193e1fb221b6686effcaf9e26ff795dace2c38b96a0763e8ec
  - v_1yHWGw8DH4A_c029.npz 7e692141d7018f87a45f314592e3fbf706e3243d8d95a7cd69ab2fe9d69efd79
  - v_1yHWGw8DH4A_c047.npz e42610f531ab102ec39ec7fd3d32655ccaacef14ca4c9e564f7c1ceadc337527
  - v_1yHWGw8DH4A_c077.npz 4e51887bb71c9a9bd15629eebd955e3bf04e1a364e32bd1ee180f5265a820c77
  - v_1yHWGw8DH4A_c601.npz 6b45fe48ea36fe80700288d48906af7c3119284eabd1248cb62c10b90d395687
  - v_1yHWGw8DH4A_c609.npz 75e479832aac2c5f85890f65040259569aad6db42c1865c202fbc8dfbf635843
  - v_1yHWGw8DH4A_c610.npz 759282a811939f82c50d27d028bf50efdcc2e6895c2ecf6671a895e85d67f39a
  - v_2j7kLB-vEEk_c001.npz 1a159972277bfab6956a30fb030dae0efff13c2953b109c682df91a973712894
  - v_2j7kLB-vEEk_c002.npz 11c2b75558afba8cb796e427aea91c49c0117f4f83559c25603dc4cac4326609
  - v_2j7kLB-vEEk_c005.npz 38691a9cc5f7d5b5893d137c59580c271705481dfd4c0faa3a1f9e2deb10c233
  - v_2j7kLB-vEEk_c007.npz 1a61f41253224bfb6f3c25acaee18b09a57467b295a8f6f6f957c154076de5f4
  - v_2j7kLB-vEEk_c009.npz be40ebf5d07a342be9e0f625f96fe6ce57427f6943d71a776c8090702a154232
  - v_2j7kLB-vEEk_c010.npz 1a8c135d434e976571180a71ab743cfe2a82ea4d8eff709255ca4a9f98129321
  - v_4LXTUim5anY_c002.npz 22bed5144ee9381ca51fd7b9cec34313cfe2e20263d90cde2e4f16043bce3997
  - v_4LXTUim5anY_c003.npz 421b5e6911221bb67538ddd23f46d1efe92561b642cac3cadf118aee2e1bc302
  - v_4LXTUim5anY_c010.npz 5665a9a874d74eb7fdb1b21199c5d2023d006d114fa1b1a38cb5656a8c557282
  - v_4LXTUim5anY_c012.npz 5df00cc198d2d840cbc684170b471e0c79e11e9ae465c9219415f5d11077be3d
  - v_4LXTUim5anY_c013.npz 9ac4150484e8a685be39d4d222d9c9299b84f867958e6d95a1915ce349315bbb
  - v_ApPxnw_Jffg_c001.npz bc11724872f7711055ea4000c1c90b1e5e2929b65138122b5a4a92d31890d53b
  - v_ApPxnw_Jffg_c002.npz c261c578640dd38b23434f8034913e8504ce16c4d3baf54857c2935be9f5caf5
  - v_ApPxnw_Jffg_c009.npz b936a742b5550e43884ddd759fe15a335e9d784b840492f55f98077a17b5cfe4
  - v_ApPxnw_Jffg_c015.npz a033e833e12188384ff2bd925f6e545d74851d9af2cf05c67b79d881857133c2
  - v_ApPxnw_Jffg_c016.npz ba216d866bf9c06400ab8caad1fc3b80a69fedc65010704c9b7e3e9a3605fb8a
  - v_CW0mQbgYIF4_c004.npz 7c876a98429aad8e27a30b77dabce468f498e53f68989c0b244acd2421617db9
  - v_CW0mQbgYIF4_c005.npz 85c4e60fd1bf84ac6ec79bc6c99878316d7be772ee9b139a24616e5d2a949f98
  - v_CW0mQbgYIF4_c006.npz 9275ac88da1a56fe57b9d53ad22361e7d57de8b4c636113aca24cf12c0b0fec6
  - v_Dk3EpDDa3o0_c002.npz 37ab24441291af1d46084442af3427567f2b9d90996372af5ae93bab82a4e1f3
  - v_Dk3EpDDa3o0_c007.npz fb8ab301be9047d4579fe5c5df91593d4f8ff2fecb304ea70db2c413aaf6a143
  - v_HdiyOtliFiw_c003.npz b6397987417055ad9fbff3cf13472e6856051ba48e74daf0b76f1e971552d5df
  - v_HdiyOtliFiw_c004.npz 892f68adc71a4a9b9f8edc042ada5bb199701a0f46333da9f11f3b348d6f4dfd
  - v_HdiyOtliFiw_c008.npz f9421355b675e184c8ec8489f27bfa4d972794c44f69e9603c2a439971bd9a2b
  - v_HdiyOtliFiw_c010.npz e1d04befd14ebbfe7bba7f587324e365cf2d0e377a7713d219fd68f483604812
  - v_HdiyOtliFiw_c602.npz da38786eacd7647a6c2ddc7d538fdaf5392247d1aea0bebe4be8067fa4c06607
  - v_dChHNGIfm4Y_c003.npz 7ceff6d5afc24272fb196f9e229d1ec08902b03d6b2b92da7eb2e66d4dd72c35
  - v_gQNyhv8y0QY_c003.npz cddaec48563f9824855283cfe8931fde5da6cc8f347f41a7f794267fcb598e07
  - v_gQNyhv8y0QY_c012.npz 144beaa376048cd1ee9924cd0822219d0f60f6f93d21eb0f73560dd99f8f5712
  - v_gQNyhv8y0QY_c013.npz d92b41d7a05fca02bdaf76cd5daf5c2fd780c24a155b218aaea3f389dc8aaf79
  - v_iIxMOsCGH58_c013.npz 5d00ebd2154af15edb7486baf10b677e3148f600ed089922ac03867251cce30c
  - v_-6Os86HzwCs_c001.npz ceeb62d47bcbb26ce0c73a8c0b194f8d333cb6fe4ff5a86425bbba092be4420d
  - v_-6Os86HzwCs_c003.npz b7b80e4ffbbe37e93a03af4663d95dbb79a7fef96cbd1cec3d4fc1d37d0ec19d
  - v_-6Os86HzwCs_c007.npz 630582f43958083f0e312100096a32a02cf076e5bbd50a3c09bfac129f67a0aa
  - v_-6Os86HzwCs_c009.npz 81c45927d0b59733dbb8a101df611963ca722f507b177272856cf6cde1b068a4
  - v_1LwtoLPw2TU_c006.npz 22edce685022e2a8ea58702ea2926753cf7c55ff7e50c76079c989440e4ad8e7
  - v_1LwtoLPw2TU_c012.npz 7cc850280ac56cd58386d2e6443876931987eb41e61de58a1dc84c4ca9e212a5
  - v_1LwtoLPw2TU_c014.npz df1cf85e2704691d96fea07adac1ab24e7a15af67712514123797fd6b364eb0f
  - v_1LwtoLPw2TU_c016.npz 9f2fceff4a08f0e75f197897c314c86bab16f886fdca57b21c712fa454864b64
  - v_1yHWGw8DH4A_c029.npz d3b8108df3c92cdffbb2817b87cb6054bca2581c936dfe627b5e3f93b96546d4
  - v_1yHWGw8DH4A_c047.npz 10e4996e0829ebe9b7dc840bbe794aa3dca1e525f7e1c33169d194d9c217454e
  - v_1yHWGw8DH4A_c077.npz bc499016bb4ad42e8b327b3ca22e67b432f21a47a5bfd863b51bfe8cffcdf1d4
  - v_1yHWGw8DH4A_c601.npz 9259aed5d7d688dac922e617984cea8561a6bb46a541ddc5037160e30c029423
  - v_1yHWGw8DH4A_c609.npz a3622d2618a8f4b3bd94c016e94bbc0483896b634def88c9131cba8656828a22
  - v_1yHWGw8DH4A_c610.npz 6d1da567cef0c4c5a7fa64ca807cd093f831ba33e60386713b8c160fc44ecf19
  - v_2j7kLB-vEEk_c001.npz 49944d719de3ddc348f38c818cd29ee9de52c1424aa0991ea5bdcb389ece50cb
  - v_2j7kLB-vEEk_c002.npz b8b2d72dea01acc697a70559f55f25686e4fb28b6f1305426595ede674c2d87e
  - v_2j7kLB-vEEk_c005.npz 54439001d0d7696ecbe1ccc274dac0329235c7f42b93f8c65fc994820fd216a3
  - v_2j7kLB-vEEk_c007.npz b82cb5c74ddd4ddc3856ee87567eb770f66f0a866fe31b2d7a5fa119da9d76e4
  - v_2j7kLB-vEEk_c009.npz a8adf04f10f378d4f2f1ad3416b1d5c4c4f64d34344af7591f72d797cd6253cd
  - v_2j7kLB-vEEk_c010.npz 12d7a502cff998350ee47bec5181c13744b5e442fcafd8dca7c5daf99aba7a13
  - v_4LXTUim5anY_c002.npz a0ffb02ceb0a3133325756104c2ecb42cc66f01ae9a0ade09ec6c83a41da3a53
  - v_4LXTUim5anY_c003.npz 2932f71f30bfd9fe64a5d30c74bd81497b9480d7febbf5ea055070db57da869b
  - v_4LXTUim5anY_c010.npz a3291f23e0ee7f177db57ea35b4eba400e264825c5c1bccd70e6fbb3998bbbea
  - v_4LXTUim5anY_c012.npz b12d067824216018aff9021aae7f9ae8e53cec7d158af632d9412969b80c9e68
  - v_4LXTUim5anY_c013.npz 593a2a91e0ae3230fba39bdafc2ec3e3298f76194a3f714bed07bd664da9572a
  - v_ApPxnw_Jffg_c001.npz 1141f198066d61113fc3ae5a4218facdd40aeb2a7175ac77d85c3dd4de9f3843
  - v_ApPxnw_Jffg_c002.npz 66aba9bcc5a6cb16755ff30a456396b5b705d795c3a101133928ee757ecb7d80
  - v_ApPxnw_Jffg_c009.npz e6afcd2732cc92610f7724c704cb2cbbf50b8567385ce7bb9c6e59445529317c
  - v_ApPxnw_Jffg_c015.npz e92a83f96c70203776d76ea91a5cdb88c096fab5181413fbd9604142ecbef2db
  - v_ApPxnw_Jffg_c016.npz ca37d50528b647622c6c7f7f1f786d592a6843accf224e7e8fad8ccab8fcb2af
  - v_CW0mQbgYIF4_c004.npz 74ec7390bfbb097d417d5b60ce1812b987baf79a28c3364a0b1f55fa90a829d8
  - v_CW0mQbgYIF4_c005.npz 9842a0462688bae54d5e11e5280a050ff03df6d884ea96a652bed0a96bc5d39e
  - v_CW0mQbgYIF4_c006.npz 2c707010b9e59755397a6698500e054cd5705b54b6707e3d3449ad2ca27910aa
  - v_Dk3EpDDa3o0_c002.npz 079160871286c1fecfc4145e0cc9f0e117ae35fc19929ad2eae703d52bc6352e
  - v_Dk3EpDDa3o0_c007.npz 16cdf38702ee41bc76fc370a515f362a5b896cde7142ae3d47e06cef6c212fde
  - v_HdiyOtliFiw_c003.npz dff2c404dc166888e97bb0cc37f99b4d22f745b2cb2865f2f6c6038c5f4a73a8
  - v_HdiyOtliFiw_c004.npz d41991100773938d4982807474af30dd6d9f30269a1d186cafdc4d0f40974a89
  - v_HdiyOtliFiw_c008.npz cd2f6ff85f64f2dda051b3cf8979bcb3a7e3d9ef1e963a53aba05f91deb7c5d6
  - v_HdiyOtliFiw_c010.npz 2212b93ea1149af72a6423bf5b2d7441c3a26b6b2ac92621a6b0f594983ef587
  - v_HdiyOtliFiw_c602.npz c4b0578cd92491d30b2ba0c4578b1525646f16063e45579a5311e51182fd408c
  - v_dChHNGIfm4Y_c003.npz 0bca431590d39a12fdcd0a6c297e9e83ecbbad6654766ed5b7b840ffb4e0cfa8
  - v_gQNyhv8y0QY_c003.npz f77b2ed7c23a901fca3ae7e8921c05b633ed3a390dc2857bc85153e43f589f5f
  - v_gQNyhv8y0QY_c012.npz b36b506ac06297dd47cb9931fb8f34bb967a0aff95016eac251d151a991688b6
  - v_gQNyhv8y0QY_c013.npz d4c5eb28154c06fa59e92e977735d127e40d9f19981e5ad308367df8ea077393
  - v_iIxMOsCGH58_c013.npz a68407be8dc7e2be9e0e80b399b2ef8c48e38b0315c4202e724625fb9c765050
- SportsMOT val caches (D10, 2026-11-12, after the pin Ruling 2026-11-12, code @ b88aa4e): expensive `runs/dets/sportsmot_val/` and light `runs/dets_light/sportsmot_val/` (45 sequences each; repeats in `*_check/`), A == B within compare_dets tolerances on all 90 sequence files (max box and score differences 0.0); wall 55 min 46 s for all four passes. Mean ms per frame excluding frame 1, pooled over frames (the same method gives the train figures above; batch 1, RTX 4070 Ti; exploratory timing, other jobs shared the host during the R50 B pass): light 12.39, R50 43.13. sha256 of the A files:
  - expensive:
    - v_00HRwkvvjtQ_c001.npz 237a6f790172c76a2acfc9ef2d142c5d61e46353cc24147d214764c28a3990ba
    - v_00HRwkvvjtQ_c003.npz 2edbcf86cb8fc926e3b9bb5045eddb8700cafc149bc903ced921ec517d0e55a9
    - v_00HRwkvvjtQ_c005.npz 4af2d244073e8b4333da14e448d463317b20435b385ba46aa077cf7000ba6a98
    - v_00HRwkvvjtQ_c007.npz 22182f6bf9ac9da25ba952cf0fdc8a96c5d830a0ab6c79fe513a5c3f9f8b2c43
    - v_00HRwkvvjtQ_c008.npz 5a212426e42f6bcd58048ee5ac048148af2d4825fc48d4466e40489bc983d97e
    - v_00HRwkvvjtQ_c011.npz 321f1c93649c21cf050a16e84c09adae346fea46205c8cc115fa40bde068c965
    - v_0kUtTtmLaJA_c004.npz fa0a366dfe5206f65a2253a2dd0694d2af5540e65aea83d18510cf98128ac502
    - v_0kUtTtmLaJA_c005.npz 3168affc6ac291b128592d38119cb8aff0998bea141d2e196219a0709e4dc809
    - v_0kUtTtmLaJA_c006.npz c6d401d138f8c99cc1abdf5ef01c84eead6cc60420822c195adb46d6845892d6
    - v_0kUtTtmLaJA_c007.npz 824f748d4eba4d32620a93518fa766d3805c54462b19f7d2ec514514db64006d
    - v_0kUtTtmLaJA_c008.npz 869d15a04fa103d1722a269fec84a941da2011dfcc0a6f1965e321a1bd9f45fd
    - v_0kUtTtmLaJA_c010.npz b322ccdc605bafb701e5f12d548b1e652215f116c605ffce98d23c0994cee0e4
    - v_2QhNRucNC7E_c017.npz 5515e38593b348216f56787d0d1be838d613f616589a5d7d95dead112aedc6d9
    - v_4-EmEtrturE_c009.npz e7700bd154bd31d75faeac5f5c23a19574d36b48899a5dd0206f91c34bd302b1
    - v_4r8QL_wglzQ_c001.npz 9d3ef7e9d547a2a6438c38789e14b583b6ba9917e60d292352ddbb66b4c70ab7
    - v_5ekaksddqrc_c001.npz 24d54ad13e8f7370212d67db8bc7bc092e8ffde0036e4e8d1bc2ac8adb60c445
    - v_5ekaksddqrc_c002.npz c14796b40d33aaa77e2408d65c036447db5ccf392fa48514d506822826c8a99d
    - v_5ekaksddqrc_c003.npz f264da32212c001580c7f64c2e95bf1d4545066d0691090d760acff10c342453
    - v_5ekaksddqrc_c004.npz aa9310cc8068d5d48e71125b77ffaecaf9621691ca51710a1d57c56eaea18fca
    - v_5ekaksddqrc_c005.npz 8dd5f7f9dcd83eaf35d38dab4116b5f2e26254190af32a6f15ad97d17db00724
    - v_9MHDmAMxO5I_c002.npz 5ab132ccdd1c3a15ea65c07d6598eef2ae5387c73865cb440133860844a04c20
    - v_9MHDmAMxO5I_c003.npz 1e00ebbaf6b72190391b2befb1bc3884e9c8c8c2fdfbe8f84ec3f8ae1c7dbf37
    - v_9MHDmAMxO5I_c004.npz 9c39f9c8f7f1d4569966995419cc6beb100912466cc171ba38cee0f0c3fab785
    - v_9MHDmAMxO5I_c006.npz 8e4518a3cbcbae998ae5d6e568d40211aa59dad4fe321d0e492aee08b783ea3d
    - v_9MHDmAMxO5I_c009.npz 0ecf3547c60f8de27040aa52a245bda06ad2120cb6369604c2546a8b67543250
    - v_BgwzTUxJaeU_c008.npz 8975bdfb1002642133c6719f9d9e0b4791fb9318731ca3e808da3d5e90489bb1
    - v_BgwzTUxJaeU_c012.npz 108aa8276aafe7d5b01c91e66128c5be6bd57b4455745ab3f97b95684e53afc8
    - v_BgwzTUxJaeU_c014.npz 7cd717f508b6b9042cf05a32c4c3226c4a41169d4493fbc01bdf14c54dd4e5c0
    - v_G-vNjfx1GGc_c004.npz 93e8cea4cf0c741902ebb5a2e46577f8a357dac43da68e3f08d247bdb43af787
    - v_G-vNjfx1GGc_c008.npz 866f46047d284480a6c4dfd389989dd99ea396c521482fa9801067b8a17736f4
    - v_G-vNjfx1GGc_c600.npz 1275516edfe7974c7c3d90c49904d18cfe01023231f54d3711e00d426d74a5e2
    - v_G-vNjfx1GGc_c601.npz b006cb75fde0493fbc47a1527f2a83db298b7f055fccb1a0693cf58d062a3358
    - v_ITo3sCnpw_k_c007.npz fa004dcb5c0f00aaeef7d97a75aebfaa99f518299da03b9d0c14957065306042
    - v_ITo3sCnpw_k_c010.npz 091d00744d200c27b2f34bbeeb825dd4806bca845cf39c1f83f271d10371986f
    - v_ITo3sCnpw_k_c011.npz 2d981b4c1feaf4700fc5b00d78b1a1fe361359a917fcd15dc998abdf6003b4b4
    - v_ITo3sCnpw_k_c012.npz c086df6ebcf07c72733beb3cec00936915885643987e6776b878e9a5de02100e
    - v_cC2mHWqMcjk_c007.npz e994cbe154f2c3424172959a4ed0f4ea4705bb9baac554f2d12d25633bdd1c4b
    - v_cC2mHWqMcjk_c008.npz eea09e949a22a33e7fd519ccbed730446780243597eaa3d189960bef2a03dcec
    - v_cC2mHWqMcjk_c009.npz 75791222ed6743dfea53bfe9440af701645977cd2154ea536fbfc81dae643bb5
    - v_dw7LOz17Omg_c053.npz fd7791bfef3d9526e807f553d676638db540814ba8829130b266d3046d8f33da
    - v_dw7LOz17Omg_c067.npz 084ea0b207c9df2a882f00543c4ea97db830810b3b236a77bc138c7cdbc5d92a
    - v_i2_L4qquVg0_c006.npz 3a0cd8625ce691fe103807da8d3eaeee9a6ec01fb828beafbcaf49f756e64228
    - v_i2_L4qquVg0_c007.npz 751568bac09a31a56940853c0ca69f3985d2516ea53fec1c3afda245b9e9e2f4
    - v_i2_L4qquVg0_c009.npz ceb3f0d32773cc03f8c4b259c326264eaef15e703a1161b33154c24ad86ed1b7
    - v_i2_L4qquVg0_c010.npz 74860be59b551a855888c768b3734f52f5ab14ebacc758c9ce0ad31a5db93265
  - light:
    - v_00HRwkvvjtQ_c001.npz aad905bdb967848253fc96e55843b5a6defc50d139e63c335a3e834428af3152
    - v_00HRwkvvjtQ_c003.npz fbc131e94540058dec229db1dcada05c9fd1e55065f97386bd293b13b1e18ce1
    - v_00HRwkvvjtQ_c005.npz 4b9004051f1eb90d34f17d55142c9d9695fc384802ed418ea5717bdc438785fb
    - v_00HRwkvvjtQ_c007.npz 687f064a5e742b7c60ec524609584e71c54cd06dae142dbafcca81273ca3eb99
    - v_00HRwkvvjtQ_c008.npz b9129eb1eb409c771de2f714cf63c986e9a78fa50aa144741ac2c7542342e7f8
    - v_00HRwkvvjtQ_c011.npz 2f3cf6ec04e2b1aff8c0d4c9682de526fab4066e59b6d1d35520173bd36106bb
    - v_0kUtTtmLaJA_c004.npz 368ba4026dd062b428b0e2ae2614b9e1cacea8566d231104b5c85e7cc530d684
    - v_0kUtTtmLaJA_c005.npz 7e30c4ebb8cc76c9c39d0d18200b9485dc6e7bf4bace488a8bc32fcfe009c852
    - v_0kUtTtmLaJA_c006.npz a8a3bda406b17c538e90b71abf5dd9eb7e45beb3b5bab24c9bf218f15301ebe9
    - v_0kUtTtmLaJA_c007.npz a8b779cd742c391cb871d2333a82223c2ec61d410026ab721339a6c3e7c8f5ea
    - v_0kUtTtmLaJA_c008.npz e8db250c82d050d8ad2da21fe9e1e60879cc88d60c10867e56c68b686009cd9b
    - v_0kUtTtmLaJA_c010.npz 2716b34679ce189e4b7dc35f3df9c26d02a0ccdcb07adeeaccebfd25b0966d11
    - v_2QhNRucNC7E_c017.npz 4d2a4253507baab4d4d9de4ac1ae78b46f0e2072374b96fa14c59962db60d5be
    - v_4-EmEtrturE_c009.npz 08c2fc550a47c977e85c5e644cd0462fa0c2bc8f2aef3b2953f64e588389086e
    - v_4r8QL_wglzQ_c001.npz 903c5c124266b5209632331b9306209fccc188a121c1ee1356530e48c2e7160e
    - v_5ekaksddqrc_c001.npz b65c99fb7b647f379ef9a7ba9cad3cd569025c7d11d686a8bc7ddd6d26c0b656
    - v_5ekaksddqrc_c002.npz eef09a69e6e4ec49a9b4ef42a51c98a73016e70808d0a93f98441d2f4639c561
    - v_5ekaksddqrc_c003.npz 8c8cb9df03599573563114f8cc8eadf7827cac853b1842e1393accbcb5c9026b
    - v_5ekaksddqrc_c004.npz 9543581661b25831fb1abbd6a412132f8a451ad900fd43628d4dac32ac78f612
    - v_5ekaksddqrc_c005.npz 3b7ec11be1c0fee5883cf8d80ba620897b5074fadeea8b403290af335b0a8d96
    - v_9MHDmAMxO5I_c002.npz e9898dafbb497fb429fa34b7db62a3f2758e0e25a8b8497f35611cae89058fbf
    - v_9MHDmAMxO5I_c003.npz 50815dff0c5b807294cbf6913ca6f6866a68481a1942a5a300e6c04fe8be4451
    - v_9MHDmAMxO5I_c004.npz 84617b6dc2f7879adff834b8785e099b212d5c9b5c02bf0e50b0e7eed84de534
    - v_9MHDmAMxO5I_c006.npz e359ae0256ec3b09a2f974818934ffe3b1bc3224f4715dd958b2c21d26cd041d
    - v_9MHDmAMxO5I_c009.npz d437f884dbbef94acd15aa6ba7c59f3ce31f20a7a195104261c555b1b2d2de42
    - v_BgwzTUxJaeU_c008.npz e40b5156f6398b4cea83ea1ef150aaa2e358fa30f10814340f81eb41ec5ebf86
    - v_BgwzTUxJaeU_c012.npz c25e59997508de3babbfe3738e615da4f93959339da20c9d2d3f9149ed9126ee
    - v_BgwzTUxJaeU_c014.npz 0ae92676be61599cbb9a30b33bcd67da24e9c5719dd15c7665f4cd50ee54a810
    - v_G-vNjfx1GGc_c004.npz 383fc934df3ff60ba03e56bad2a86b0ace522ea8513a5acd05c7c8ee30dd1863
    - v_G-vNjfx1GGc_c008.npz 9440c541a960ffe7a2b50f57dddd72ec1a8e456e1fef8cc77427631bc021a2bc
    - v_G-vNjfx1GGc_c600.npz e5a2ba68ae92b4db6d368134402d6ff6705c0ed2bba03d3988d5db2c1cc333b9
    - v_G-vNjfx1GGc_c601.npz 1984ccf2f771c630f55afc8929e166084d8842dddea0e99d0f1407ff54a28b23
    - v_ITo3sCnpw_k_c007.npz a42f9ed6ad49ec20c4019b92ca47f5e8d913e9773ccac1974704632ae3dc6061
    - v_ITo3sCnpw_k_c010.npz 847338017d10f1e03a9b6152f4ac0c7f51f538a644aaf0ab8b901effa1348156
    - v_ITo3sCnpw_k_c011.npz e0943225290e5a08936b5e0bb4bb29c8257f98ae8be3408421fe5bc02fdef8ec
    - v_ITo3sCnpw_k_c012.npz 7f1adb99a9f2f8a7d136703fe51563b9d0398950379dcaeb18dee0edeafd1cc4
    - v_cC2mHWqMcjk_c007.npz bcf2a2cedf166fe358a798314a23ae570af319edc7f561772c5988f2855c082b
    - v_cC2mHWqMcjk_c008.npz 848d3f548e9f53bd17f77d28b571a08b6c2ab15c16dcc139120e43839fa81693
    - v_cC2mHWqMcjk_c009.npz 50318f5d4c69a6f35b5a6bc7da8c831ecb0cef8fb75cec06e454063f1e1562a8
    - v_dw7LOz17Omg_c053.npz 1db3837936b35c6ea8483e69ead7a2289c437356a482a799461d14bed8a2f064
    - v_dw7LOz17Omg_c067.npz 50896089b5843f2dfb3b5832906279451128d83d874f145ce4e90cbe083da202
    - v_i2_L4qquVg0_c006.npz 88634cc15b4ba9602251304a844e1eb71792cb68017e8bea3aa9821c19e4c8e6
    - v_i2_L4qquVg0_c007.npz fe3bea283f11262fd032a5228b748a33b98a2b76c90effa6717f4fcb21849478
    - v_i2_L4qquVg0_c009.npz e98b67f54b1fbb219519a044c5dd9a4fe27b7c62737f44ad93e9b4265d797626
    - v_i2_L4qquVg0_c010.npz 09fef17e07ed6b30d48cf9ab52e660d14dd7bcc4ff4123578cf857b2277fd0ba

## MOT17 train (D16 gate data, G-0035..G-0037; first use)

- Source: data/raw/mot17/MOT17.zip from https://motchallenge.net/data/MOT17.zip, 5,860,214,001 bytes, sha256 7b486bb2af5cfedbfabc020511ff933a3edbf12182ce4985eec1a210f20f9e06 (downloaded 2026-11-25).
- Layout: data/mot17/train/MOT17-NN/{img1, gt/gt.txt, seqinfo.ini} from the FRCNN copy by scripts/mot17_prepare.sh (2026-11-25); the DPM, FRCNN and SDP copies' img1 files and gt.txt were byte-equal for all 7 sequences (5,316 frames).
- gt.txt sha256:
  - MOT17-02 2e3ecb488da8886d3200d402b2b08890c6d2879923839444e9b74fa43a551440
  - MOT17-04 f8cfbe36ef38a2e1857d7ebfe7d754b2355a3ffb9e1f9cedea435e86e4fbc948
  - MOT17-05 ed74c54176b21b38cb690eda79a4755cf16e4c4a9ca2f019b0ba8904636174f5
  - MOT17-09 592f0d5b519c03b35bb1578c33d726460f63abb91ea0c515f87e8d6d76be001d
  - MOT17-10 f8cca05d98fa36d8b6f2b807e03d32407d00d40299d679e4da320e42862677c0
  - MOT17-11 4952d6e4efc705c90688e434fd138a55ada2c0d5f576ba3847ee102fc18aff93
  - MOT17-13 4827603ef87bbd61123cb4c5f194b3bf23531bd78ed9cd916084e53dca998013
- Caches by scripts/d16_caches.sh (2026-11-25), each computed twice (A, B in *_check) and matched by sdb.compare_dets (max box and score difference 0.0). Lines below are read by scripts/d16_mot17.sh (format: sha256, two spaces, path):

```
04a86ad735d69d7b67d4d76e661421aaa22d879fb0976f6203c0f68df8b9a216  runs/dets/mot17_train/MOT17-02.npz
9a6861f1ffda5d01397ac88bc2c48a241b80bd4ca953f7565a88b2a9b1f652d2  runs/dets/mot17_train/MOT17-04.npz
510947acf2698d92f8dbf95b0ec8f067fa37700cd0f0d7b0f18f214b1babecc9  runs/dets/mot17_train/MOT17-05.npz
1a3db1ceca338b06c66998ec5a85669619bebae41803156d745712204d191568  runs/dets/mot17_train/MOT17-09.npz
35af013b7e7a35170a335a69221464684aa5ae82d9869ee4c4919b7fe5ce8615  runs/dets/mot17_train/MOT17-10.npz
94165344c16c11f4115d1e31e56010c3e6991893463838825dbd1ab2902545c2  runs/dets/mot17_train/MOT17-11.npz
bed281bc0e22b87583235b64d6f8a8549804fcd0792ffb3d3724c8a64f0766b5  runs/dets/mot17_train/MOT17-13.npz
b40710f187657387161f5df2b033663e4985d91820ffa5f4507eccfeb4a5e41c  runs/dets_light/mot17_train/MOT17-02.npz
4bfee59d22bcb16ca8ea16c783c83e563718704529923d955678d4bc7b02bf77  runs/dets_light/mot17_train/MOT17-04.npz
b0a71c271c2ae842633709113cf1460399e902e1508373f9c8d9415bf65bd275  runs/dets_light/mot17_train/MOT17-05.npz
a2bd06d3a09a9aac47125d2aecd6b4015a6063cf72aba95f785fec47266e1640  runs/dets_light/mot17_train/MOT17-09.npz
e4c1258088c88e496efade452c47228cec5f9f0b5e0f67dec8f1dada36608b88  runs/dets_light/mot17_train/MOT17-10.npz
6a21e4c937d202cc849bd9327e2beba730ffe7f05a419964a5a5bea2f95393fd  runs/dets_light/mot17_train/MOT17-11.npz
5c0f7afcca86045ad406e3b1b96a244f0895ded6a7d1619cb506f1b1830bcc3d  runs/dets_light/mot17_train/MOT17-13.npz
```

## Single-object tracker models (D16 carrier "sot", git-ignored, pinned in sdb/track.py)

- data/models/sot/vittrack_2023sep.onnx 2990f0b7cd44d92afa48cd97db6de7be113fc1d9594fddb74e2725c10478e91d (opencv_zoo, media.githubusercontent.com/media/opencv/opencv_zoo/main/models/object_tracking_vittrack/)
- data/models/sot/nanotrack_backbone_sim.onnx 530bdd0cd00f19afab79a863e71ba71e3312395a5dc9151af675082bdaaa2fc4 and nanotrack_head_sim.onnx 0d8c0637be849f092cc7236cae02e55c8b9455ebe37ba50601d6115db4247cd9 (raw.githubusercontent.com/HonglinChu/SiamTrackers/master/NanoTrack/models/nanotrackv2/)

## DanceTrack val caches, path-form sha256 lines (added 2026-12-01 for scripts/d19_val.sh)

The same sha256 values as the DanceTrack val sections above (expensive cache 2026-11-06, light cache 2026-11-09), rewritten as `<sha256>  <path>` lines; every current file was hashed on 2026-12-01 and equals its recorded value.

```
454304afc1254ac8b03368914a0f8e15054aa75ad1d324a8fe0d4afb9fcd957f  runs/dets/val/dancetrack0004.npz
0cbdffa63c2f3fe94e83c95fc33c8b08a9e2e368bb98af41ed1b3eb774dd06e4  runs/dets/val/dancetrack0005.npz
c621552e4209c05b87d28aa4ad0e0ded8d23827022b840346ee4721d3b59e816  runs/dets/val/dancetrack0007.npz
2d377b6acca63db4a8ad3653828c6e4602f7dcca4d71cc239f657522a7afc2e2  runs/dets/val/dancetrack0010.npz
abf0bdfbb7ae10d51901413dc51e866112d1696379a4483e69f6bbde28d99785  runs/dets/val/dancetrack0014.npz
064f188f7fbab384ae45d6f28fdf9c15379d14b172ff34863767ba24a7c5b1f9  runs/dets/val/dancetrack0018.npz
538e79408bc0c035307a8df111aedb52876152955685084f7818d83968affa7e  runs/dets/val/dancetrack0019.npz
b188a01be592bd4df6eb3ef0fbbc3b947c13616fe37d075b8de02a72fc567167  runs/dets/val/dancetrack0025.npz
4a6f520e7b3b9e74a985cb03219e4ec50b57fa7019a4c232ee8a73dc7a79905c  runs/dets/val/dancetrack0026.npz
3f533f276699adb7fe5541e44a24ef5db2f631b273ddb24993ba64963b1f0843  runs/dets/val/dancetrack0030.npz
6d8ccbd92cfbdfbf2e26f3a107274d30a9e4cf52f5f44b9afe3d8fc6a6b8ce74  runs/dets/val/dancetrack0034.npz
f32e53332d880d230085f3ef6eb9bdf9a878cd4aa21087e2af73dbfee3bb2147  runs/dets/val/dancetrack0035.npz
19ed66fcf25fb2dab750e3a1132f97c14a1f41231b9be8ecd663c77d2773e47f  runs/dets/val/dancetrack0041.npz
2a73cf0e934a85f31d1d748d76cb576afd97a8e7b4c41784ce7d9672c3f3c173  runs/dets/val/dancetrack0043.npz
52234ed1a649f1199c8acf4f8cd5cd297f74b25ec750784fafab01e2256a2677  runs/dets/val/dancetrack0047.npz
80e016a5a632c443247993c9d41490cc94fbde92973c68b7ee5fab905fbf4dd7  runs/dets/val/dancetrack0058.npz
5b2c239e54c23be43c7a8b9a2759d26390d62d2ab89d48b390e66f81da75cb77  runs/dets/val/dancetrack0063.npz
c7147e64552d85ca673e1dfd46eaa993cf13d15cf71b84007e810adc6c3039e0  runs/dets/val/dancetrack0065.npz
ea04277ac62ea0557f8f967b6203a0db94170a38e062cddfbe82786e337b761d  runs/dets/val/dancetrack0073.npz
8fd0b1a924865a82112fb1a9bb512281fbeaae8b43949ff232fc52ca1d106779  runs/dets/val/dancetrack0077.npz
3443f3ad1be09cb8f916c63c1996ace24a4864560a6a5933ca55d3ae6cac7e14  runs/dets/val/dancetrack0079.npz
b2910db9ddcacb61f6bc9d4d514b8180e06ccbb9062e3a284931be3d83ba7a35  runs/dets/val/dancetrack0081.npz
871919c531923cb74a8ac7b91e2dc5fda5d4a11d34eed1d990cc9bf4865e9a28  runs/dets/val/dancetrack0090.npz
af029198abece72808631331e87f1b45294edb260a828e7349546183e170be18  runs/dets/val/dancetrack0094.npz
eb4ceb2308c64d24161ff88e4982455fde315b9272d310120e82fa47d6348521  runs/dets/val/dancetrack0097.npz
2e7fd02d09d24a3f3e9cadf995d157acea829c44f6344a86c49e3840af573865  runs/dets_light/val/dancetrack0004.npz
287b99e160ff4a89ea1a9f2e2b9970fa10dd1a30ab4f65421db8a5bb4a8326e4  runs/dets_light/val/dancetrack0005.npz
4c56b2ffad3b64fc8164577e5e63fd740ad5ca3c797c36ef1c471a17c044f6eb  runs/dets_light/val/dancetrack0007.npz
60c1df9fe4ddfc8a0884446024973ea41bffd8c96d29e3653e048c57b0d70593  runs/dets_light/val/dancetrack0010.npz
3d4134d0a4e582acc22eff5df02b78609eea11160b7192395a0640d446d79924  runs/dets_light/val/dancetrack0014.npz
c526c4b66d7e0cd89e8d2e19e7da6d1f38261ce9b7bfaa274b69b2b2dce8290c  runs/dets_light/val/dancetrack0018.npz
c953c5eebd968d03861df009f79c4aa629869824d17861db7292340b42e0ae87  runs/dets_light/val/dancetrack0019.npz
a6a308ddc5d25f1e0a1879c3a159f926ff285dbe7bc2b3a3a1d25f623f8087f0  runs/dets_light/val/dancetrack0025.npz
e348a4108e3e23671dcfd8c94ddd52f818315d629e8d39429de7d11bc0263a1f  runs/dets_light/val/dancetrack0026.npz
15fb26946ead92f177412f395e4823115703d850778ed86015b2b145e5e52a72  runs/dets_light/val/dancetrack0030.npz
35a2cf66c5c9944f628b7d0730df4abf0abffe27b88e84aea234755a63e42145  runs/dets_light/val/dancetrack0034.npz
26a71aadbdd1c7e3d9ddc4bec5d7a02c45f3f7f3a75e121735c73669e3cd1f4f  runs/dets_light/val/dancetrack0035.npz
5d891ca9384a8015127a25111b60a116e8efeeab18477d7b2a7ffa08b0b42ad3  runs/dets_light/val/dancetrack0041.npz
53a6ffc03d2bd864a4e07892fc3602648c93a53bb4a9be7ba84dc6469a603062  runs/dets_light/val/dancetrack0043.npz
2a37551af091707276da3f77aaa98dae6d4a4cd254b5a5fffe1f204db988532b  runs/dets_light/val/dancetrack0047.npz
0aed7695446c7df66b999a0a8003a015e7102e479cb895de114b17a9464991b8  runs/dets_light/val/dancetrack0058.npz
7f3fbfa0133f68592ca4ef2d8ef2e235ee3ddd554c41fd8fa3f359b5613e9b1b  runs/dets_light/val/dancetrack0063.npz
b8db4658ba2d23da77fafc70d172c9ed8bcc31c9490d69f1f354061758dd1f07  runs/dets_light/val/dancetrack0065.npz
4784a4ce818427870e5b7432ab43e5e4770592ab591c2a8aecbd54caa609f4d0  runs/dets_light/val/dancetrack0073.npz
88e16c9a309a80837e6bfdfa08f329e7663a819122fc4eb3500bad3c0195eb9f  runs/dets_light/val/dancetrack0077.npz
df8820046e1a854bb817d3e6d02141ac0cdf7ff61fa53d01bfb23ec2ca2d6878  runs/dets_light/val/dancetrack0079.npz
858fba9b2764a47da28ecac4ccfe9c9d03cb2cffc846232cb61da1632e2bf25f  runs/dets_light/val/dancetrack0081.npz
f838c8aaebb494df4c0f7edb8aa3cf93b853b9ee64f86902eb9b58ffbbfd424e  runs/dets_light/val/dancetrack0090.npz
7a07b9138d30b3fde07af7af2b5d3c6b7e52a904cd59c2abf4322837547cc71c  runs/dets_light/val/dancetrack0094.npz
099b20f1b0792f4cb8a46a64b63708a75e2da9c5a249f354707108e19c2b6203  runs/dets_light/val/dancetrack0097.npz
```

## DanceTrack train2 (Goal 14 gate data, first use)

- 2026-12-02: train2.zip downloaded, sha256 checked against the Hugging Face LFS id, unpacked. 20 sequences, none shared with train1 or val. Sequences (sorted) and frames (seqLength in seqinfo.ini), 20,077 frames in total (corrected 2026-12-02 from a mis-added 19,377):
  dancetrack0052 1203, dancetrack0053 1204, dancetrack0055 1203, dancetrack0057 622, dancetrack0061 1203,
  dancetrack0062 1203, dancetrack0066 1202, dancetrack0068 1203, dancetrack0069 1403, dancetrack0072 1203,
  dancetrack0074 1203, dancetrack0075 803, dancetrack0080 1201, dancetrack0082 603, dancetrack0083 603,
  dancetrack0086 603, dancetrack0087 1003, dancetrack0096 603, dancetrack0098 1203, dancetrack0099 603.
  Only the directory listing and seqinfo.ini were read before the gates G-0047 and G-0048 were committed.

- 2026-12-02: train2 caches by scripts/d20_caches.sh @ 66b140a (expensive runs/dets/train2, light runs/dets_light/train2; B in <dir>_check): sdb.compare_dets MATCH on all 20 sequences for both models. sha256 of the A files:

a2a070b1a84e0bcb18be9ada3ae1ce4dc5999c9065538f2d3bbb9fe6a3a52f37  runs/dets/train2/dancetrack0052.npz
2395ff27551efaa7b0e908fb6e486dde5895b4c76abe28280ecbc057861bcc1d  runs/dets/train2/dancetrack0053.npz
e8a9b89ff2a9072c652070f82cbbe113f12339333df03c493e8460319abb97e7  runs/dets/train2/dancetrack0055.npz
78a52ae2b24c0e83a0db74a853a97785b3e06235c2e361673e5c73512b4b3953  runs/dets/train2/dancetrack0057.npz
4d18f9f434f877ba1dfc8247e5eb8361f98bbfeb0021caeb0bf04ff948446ef3  runs/dets/train2/dancetrack0061.npz
ef4b7059ac082e43354f4bd84e02a5cbc19ab47db8752d74c1c47f74bb992a06  runs/dets/train2/dancetrack0062.npz
805b93793b3a83bbb13a3dc98569a2101e0e6519d2124ecb53557d1c6163cea5  runs/dets/train2/dancetrack0066.npz
1abb8095f2c6071241fd924116900fbc2fe11b81d089cb04cb390ab61c729c40  runs/dets/train2/dancetrack0068.npz
ae5061258400e2ed6ddfbaea84d31e2111232b0496066917e7e7d57abd3ef1e8  runs/dets/train2/dancetrack0069.npz
bb9712f1ba76c8beb964bb711641cb2f4de1cebc76ad7edcadefb7d91427f479  runs/dets/train2/dancetrack0072.npz
82660493935c6d0aa2686f0a6e9fcac9d6fe8522f55185d51eaefb76a6737ba5  runs/dets/train2/dancetrack0074.npz
61bb91b3e6baa8864f0c84d3a1fd7ad0c66ec1fe3f1116d537de1c4c02c8cc62  runs/dets/train2/dancetrack0075.npz
8580acc376fddde30d7632b132c1bcd03d54080fbefe52f868bcae2bac14514f  runs/dets/train2/dancetrack0080.npz
5994b4bb21d2933b602054b48a2d9c1e1be69235710c36f03113c33c500bce30  runs/dets/train2/dancetrack0082.npz
4f029dbaf3d532571a061e76e38a5dd86b8c2fcf02e27c7c68a8eb27aacd8448  runs/dets/train2/dancetrack0083.npz
c851b9914556c317ac4bc10c825104db4930eb1782b16d6327999f1fb28f8afd  runs/dets/train2/dancetrack0086.npz
2f2a367c183a9e3d785fc9d9bb245913935dafbf189dda2d2f85ca85fbeb7345  runs/dets/train2/dancetrack0087.npz
90fae0e888c5fbd3b24d267b20779d8f38099363213e57df5a735de97d435c16  runs/dets/train2/dancetrack0096.npz
bc096459e2b4aee968d2cd2cfacb73f3ee812c0604adfe71d907c813cccfc109  runs/dets/train2/dancetrack0098.npz
ed58b45279e608f31cd3d43c7ec4a1e68ebfa64434c895bb9294b6210029771e  runs/dets/train2/dancetrack0099.npz
eafc2fa0cfbfe3eb7ef0e4974b81e53274e355b78b76e3f6e411c01679accad0  runs/dets_light/train2/dancetrack0052.npz
efd2fabfae85710378523028d77fa679539d9244f2abfb8895c58a492e6d1500  runs/dets_light/train2/dancetrack0053.npz
ad0334c5d0e76f5e7dc6eaf5329abee3512fe35fdf7cccd365b4ef0eeddd9581  runs/dets_light/train2/dancetrack0055.npz
c5c1e8889607185a336eef7c507f65ee2d7214e83d19742105232693e77346e2  runs/dets_light/train2/dancetrack0057.npz
144ddc5e889b8e53bf02278e565c0f1cb3ec5bd039e8470119fb9548fc3ab100  runs/dets_light/train2/dancetrack0061.npz
43f69b792958089c855fb03a6f74d0a4d7c548fb1b65903695ed199aab3423d2  runs/dets_light/train2/dancetrack0062.npz
a68ad38925afabe1bfba6d1db5a459af076c3dfb285d1eb19f0570de71980510  runs/dets_light/train2/dancetrack0066.npz
eb744cfaf56292b746251a10dd7402b90cd25a665bb9f971c9ab381b52927edc  runs/dets_light/train2/dancetrack0068.npz
985a30fdcf730fffa7f7c920efe54f6ab354d20516d0e1b4d00b9e82aa5c6f03  runs/dets_light/train2/dancetrack0069.npz
cf7510a2cde9f59c3f096dc39d478c661abeb9c3f2daba89251d7d3d19d693cd  runs/dets_light/train2/dancetrack0072.npz
008a5d687182f1a6618e0e4a0aa2089049cd707045e1416fb37ea373cb5bd0d1  runs/dets_light/train2/dancetrack0074.npz
0d68ca002d661dd3e786e48db0023f916949a9d0877c92144ea4f4eb97f19ddc  runs/dets_light/train2/dancetrack0075.npz
5ce867055229eb9d782174bbc6dfeeebe68d8110491697e2d91ba1c6c38a9510  runs/dets_light/train2/dancetrack0080.npz
18a437ceebe8dfec9740bc1e69c7fbb0408a62c9a01de2d18a2631a4435a672a  runs/dets_light/train2/dancetrack0082.npz
79b3e02fb686cb42e2501e050ae127fd7b140be1ca13478550d9fbfef2b50249  runs/dets_light/train2/dancetrack0083.npz
1438749e99b04ab11916ce5930262d80aaf8de555cbeec3a9b470d521f4e6323  runs/dets_light/train2/dancetrack0086.npz
8e56f9a913016be2731e8c29289085fd1b01ec78f33869eadbc5fd5d4bd7cb1c  runs/dets_light/train2/dancetrack0087.npz
b502a674dc5cbc6eab25b7e9488e73f2a5a4856651ac69bb99aaeac1ad874112  runs/dets_light/train2/dancetrack0096.npz
4e5f4073c70374080b31b5d15946283c304048b205be96aa5b810b27d56e302b  runs/dets_light/train2/dancetrack0098.npz
085b5e8bca877c5035fdd111f7a3ee2cc088dc8e2981124c2653c8f068d6ecc9  runs/dets_light/train2/dancetrack0099.npz

## RT-DETR R50 (Goal 17, D23)

- Weights: Hugging Face PekingU/rtdetr_r50vd, revision df939e661d8c52e80608d1ec566561aabd25a4e7, model.safetensors sha256 5263d5521eff3e356f6cd8a371fd5dfb891725beda5f713674f79669115cdc64 (in ~/.cache/huggingface/hub, not in git). Trained on COCO 2017 per the model card; licence Apache-2.0 (card metadata and body; the repository has no LICENSE file). Loaded with transformers 4.47.1 (huggingface_hub 0.36.2, tokenizers 0.21.4, safetensors 0.8.0 installed with it).
- train1 caches (dev, 20 sequences, threshold sweep only): runs/dets_rtdetr/train1, built twice by scripts/d23_dev.sh on 2026-12-08 (A and B, `sdb.compare_dets` MATCH, max_dbox 0.0, max_dscore 0.0 on all 20); sha256 lines in data_manifest/d23_train1_rtdetr.sha256. Dev is all 20 train1 sequences (OC-171), as in Goal 16.
- train2 caches (gate data, 20 sequences): runs/dets_rtdetr/train2, built twice by scripts/d23_train2.sh on 2026-12-08 after G-0050..G-0052 were committed (A and B, `sdb.compare_dets` MATCH, max_dbox 0.0, max_dscore 0.0 on all 20; 0 MISMATCH lines in the run log); sha256 lines in data_manifest/d23_train2_rtdetr.sha256 (written by the script after the comparison).

## PersonPath22 (Goal 18, D24; gate data, first use)

- Source: s3://tracking-dataset-eccv-2022/dataset/ (public, no credentials), downloaded 2026-12-09 to data/raw/personpath22: annotation/anno_amodal.zip sha256 14156a6f9736bcbc149cfb66ff355423e1c40e06ad6f0fbfdb6ad4687d5dd04f; annotation/anno_visible.zip sha256 a7700258b5ca67bedb464903282ef76be77423ba358daed77c08b48b660af4a8 (not used in D24; used by D25); annotation/splits.json sha256 2b5ab59119be4c979f1fa97522410ddbf3a60b954ec8e434e2c0402499a46b8c; raw_data/videos.zip (12,244,881,784 B, 181 mp4) sha256 10e49e2a995faf30a07cbc44b904cadd895f32fb8423e26f7a1a1e059b55236b. Licence: CC BY-NC 4.0 (videos and annotations); the authors ask that the data not be used to identify people. Code of the dataset repository: Apache-2.0.
- Sample: 173 eligible videos (in videos.zip, amodal annotation, fps rounded to 24, 25, 29 or 30); `sdb.personpath prepare --n 40` (seed 20261209) took the first 40 of the seeded order with 0 skips: data_manifest/d24_pp22_videos.txt (sample order), data_manifest/d24_pp22_skips.txt; 30258 frames in total. Frames decoded twice with OpenCV 4.10.0 (per-frame sha256 compared), JPEG quality 95, in data/personpath22/<uid>/img1 (git-ignored); GT, key-frame list and key-frame GT tree sha256 in data_manifest/d24_pp22_gt.sha256.
- `bb` verified as [x, y, w, h] on three eligible videos outside the sample (sample positions 60–62) before preparation.
- Frames: data_manifest/d24_pp22_frames.sha256 holds, per video, `<sha256>  <frame count>  data/personpath22/<uid>/img1`, the sha256 taken over each frame's file name then file bytes in sorted name order (40 videos, 30,258 frames; computed 2026-12-10 before any cache).
- Caches (gate data, 40 videos), built twice each by scripts/d24_pp22.sh on 2026-12-10 after G-0053..G-0055 were committed (e69fdab), at HEAD ad22788: light detector (MobileNetV3-Large-FPN) runs/dets_light/pp22, sha256 lines in data_manifest/d24_pp22_light.sha256; RT-DETR R50 runs/dets_rtdetr/pp22, sha256 lines in data_manifest/d24_pp22_rtdetr.sha256. A and B compared with `sdb.compare_dets`: 80 MATCH lines in runs/d24_pp22.log (40 per cache), every one max_dbox=0.0 max_dscore=0.0, 0 MISMATCH lines. Tracker arms (results/d24_pp22_lk.csv, results/d24_pp22_d10.csv) run twice, A and B byte-identical (sha256 88a1384f… and 8c98d334…).

## PersonPath22 (Goal 19, D25; dev and gate sets)

- Source zips as in the Goal 18 section (same files, same sha256), at data/raw/personpath22/{anno_amodal.zip, anno_visible.zip, videos.zip}. The visible zip holds every eligible uid at sample positions 40–59 and 63–113 (member names checked before preparation).
- Dev set (threshold pin only): `sdb.personpath prepare --start 40 --n 20 --stop 60 --allow-fewer --visible-zip …` on 2026-12-17 (4 min 12 s, peak RSS 641 MB): sample positions 40–59 of the D24 order (seed 20261209), 20 videos, 0 skips, none of D24's 40; data_manifest/d25_pp22_dev_videos.txt, data_manifest/d25_pp22_dev_skips.txt. Frames in data/personpath22_d25dev/<uid>/img1, amodal key-frame GT data/personpath22_d25dev_kf, visible key-frame GT data/personpath22_d25dev_kfv (git-ignored). Visible boxes off the amodal key frames are dropped and counted in data/personpath22_d25dev_kfv/dropped.json (1 box in uid_vid_00199, 0 elsewhere).
- Dev GT: data_manifest/d25_pp22_dev_gt.sha256 (sha256sum lines: full gt.txt, keyframes.json, kf gt.txt, kfv gt.txt, kfv dropped.json; read by sdb.gate_stats._d25_gt_manifest). Dev frames: data_manifest/d25_pp22_dev_frames.sha256 (20 videos, 12,837 frames; rule of data_manifest/d24_pp22_frames.sha256, written by research/diagnostics/pp22_frames_sha256.py, which reproduces the D24 file byte for byte).
- Gate set (G-0056..G-0058): `sdb.personpath prepare --start 63 --n 40 --visible-zip …` on 2026-12-17 after the D25 pin (ff4fdbc) and before any gate file, cache or run (10 min 44 s, peak RSS 648 MB): sample positions 63–103, 40 videos, 1 skip (uid_vid_00220: repeated id 73 in frame_idx 126 of the visible annotation), none of D24's 40, the dev 20 or the smoke positions 60–62; data_manifest/d25_pp22_gate_videos.txt, data_manifest/d25_pp22_gate_skips.txt. Frames in data/personpath22_d25/<uid>/img1, key-frame GT data/personpath22_d25_kf (amodal) and data/personpath22_d25_kfv (visible; 0 boxes dropped) (git-ignored). GT: data_manifest/d25_pp22_gate_gt.sha256 (layout as the dev file); frames: data_manifest/d25_pp22_gate_frames.sha256 (40 videos, 27,133 frames).

## MOTSynth (Goal 20, D26)

- Source: https://motchallenge.net/data/ (archived static site, no credentials). MOTSynth_mot_annotations.zip (607,592,941 B, Last-Modified 2022-02-22) downloaded 2026-12-18 to data/raw/motsynth, sha256 1b91a8f5bb63fc3f397caceebe50928e23843ee5703a3b4db9f7b00e9da3486f. Videos in MOTSynth_1.zip (66,076,207,858 B), MOTSynth_2.zip (63,655,769,938 B), MOTSynth_3.zip (50,891,671,383 B), read member by member over HTTP ranges (not downloaded whole). Licence: CC BY-NC-SA 3.0 (MOTChallenge data page).
- Member list: `python -m sdb.motsynth list --out data/raw/motsynth/members.json` (764 ids; git-ignored, with each archive's Content-Length and Last-Modified).
- Alignment check (OC-193), sample positions 60–61 (ms106, ms174; frames runs/scratch/ms_smoke): RT-DETR (rtdetr_r50vd --deterministic) at 0.6, `python -m sdb.motsynth align`: mean best IoU at offsets −2..+2 = 0.271 / 0.317 / 0.397 / 0.318 / 0.273 (ms106) and 0.390 / 0.405 / 0.415 / 0.404 / 0.389 (ms174); offset 0 best on both.
- Gate set (2026-12-18): `python -m sdb.motsynth prepare --start 0 --n 40 --members data/raw/motsynth/members.json --anno-zip data/raw/motsynth/MOTSynth_mot_annotations.zip --videos-dir data/raw/motsynth/videos --out data/motsynth --manifest data_manifest/d26_motsynth_videos.txt --skips data_manifest/d26_motsynth_skips.txt --mp4-manifest <scratch>`; 40 videos (sample positions 0–39), 0 skips, 24 min. Outputs (git-ignored): data/raw/motsynth/videos/<NNN>.mp4 (9.6 GB), data/motsynth/ms<NNN>/{img1 (900 JPEG q95 frames), gt/gt.txt, seqinfo.ini} and data/motsynth/keyframes.json (frames 1..900 of every video) (18 GB).
- Manifests: d26_motsynth_videos.txt (sample order), d26_motsynth_skips.txt (none), d26_motsynth_mp4.sha256 (the 40 mp4 files), d26_motsynth_gt.sha256 (40 gt.txt + keyframes.json; `sha256sum -c`), d26_motsynth_frames.sha256 (per video: sha256 over file names then bytes in name order, frame count, dir; research/diagnostics/pp22_frames_sha256.py; 36,000 frames).

## Caltech Pedestrians (Goal 21, D27)

- Source: CaltechDATA record f6rph-90m20 ("Caltech Pedestrians"), https://data.caltech.edu/records/f6rph-90m20; licence CC BY 4.0. data_and_labels.zip (11,848,898,217 B, md5 e6b96533f5d236e6c90a7311f48b4a99) read member by member over HTTP GET ranges (the download link redirects to an object store that refuses HEAD); not downloaded whole. Member list: `python -m sdb.caltech list --out data/raw/caltech/members.json` (137 videos; git-ignored); sizes and CRCs in d27_caltech_seq_members.txt.
- Annotations: the 137 .vbb files extracted to data/raw/caltech/annotations/setNN/VNNN.vbb (zip CRC checked); checksums d27_caltech_annotations.sha256. Eligibility OC-197 (frames 1..900 hold ≥ 900 `person` boxes from ≥ 2 ids, nFrame ≥ 900): 62 videos (`python -m sdb.caltech eligible --anno-dir data/raw/caltech/annotations`).
- Alignment: OC-200 failed on positions 60–61 (c07_V010 best −2 on a nearly static scene; c01_V000 best +1). By the owner's Rulings of 2026-12-23 (research/LEDGER.md, "D27 alignment: …"), 24 informative videos outside the 40 gate videos were checked (23 outside the 62 eligible, plus c01_V000 at position 61) (RT-DETR rtdetr_r50vd --deterministic at 0.6, `python -m sdb.caltech align`; numbers in research/process-log.md); sets 00, 01, 02, 06, 08 are prepared with img1 frame k = .seq frame k + 1 (GT unchanged; `SHIFT_SETS` in sdb/caltech.py); post-check on those sets' 10 informative videos: offset 0 best on 9.
- Gate set (2026-12-23): `python -m sdb.caltech prepare --start 0 --n 40 --shift-sets 00,01,02,06,08 --shifts data_manifest/d27_caltech_shifts.txt --seq-manifest data_manifest/d27_caltech_seq.sha256 --manifest data_manifest/d27_caltech_videos.txt --skips data_manifest/d27_caltech_skips.txt --members data/raw/caltech/members.json --anno-dir data/raw/caltech/annotations --videos-dir data/raw/caltech/videos --out data/caltech`; 40 videos (sample positions 0–39), 0 skips, 21 shifted. Outputs (git-ignored): data/raw/caltech/videos/<name>.seq, data/caltech/<name>/{img1 (900 JPEG frames copied byte for byte from the .seq), gt/gt.txt, seqinfo.ini} and data/caltech/keyframes.json (frames 1..900 of every video). GT on frames 1..900 of the 40: 85,706 class-1 boxes (616 person tracks), 19,267 class-8 boxes.
- Manifests: d27_caltech_videos.txt (sample order), d27_caltech_skips.txt (none), d27_caltech_shifts.txt (`<name> <shift>`), d27_caltech_seq.sha256 (the 40 .seq files), d27_caltech_gt.sha256 (40 gt.txt + keyframes.json; `sha256sum -c`), d27_caltech_frames.sha256 (research/diagnostics/pp22_frames_sha256.py; 36,000 frames). `python -m sdb.caltech verify --videos data_manifest/d27_caltech_videos.txt --shifts data_manifest/d27_caltech_shifts.txt --data data/caltech --videos-dir data/raw/caltech/videos` checks every frame against its .seq and the shift against SHIFT_SETS (ok, 2026-12-23); scripts/d27_caltech.sh repeats it before any cache.
