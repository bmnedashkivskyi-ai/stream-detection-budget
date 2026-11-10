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
