#!/usr/bin/env bash
# MOT17 train gate data for D16 (G-0035..G-0037) from data/raw/mot17/MOT17.zip.
# Unzips MOT17/train/*/{img1/*, gt/gt.txt, seqinfo.ini} (not det/, not test/) into a temporary
# directory under data/mot17, then, for each of the 7 sequences MOT17-02, -04, -05, -09, -10, -11, -13:
#   - the three-copy check: the DPM, FRCNN and SDP copies have the same img1 file names, and the
#     sha256 of every img1 file and of gt/gt.txt is equal across the three copies;
#   - the FRCNN copy's img1 count equals its seqinfo.ini seqLength;
#   - layout data/mot17/train/MOT17-NN/{img1, gt/gt.txt, seqinfo.ini} from the FRCNN copy, with
#     seqinfo.ini name=MOT17-NN-FRCNN rewritten to name=MOT17-NN (TrackEval reads seqinfo).
# The train set in the archive must be exactly those 7 sequences x {DPM, FRCNN, SDP}. Any failure: non-zero
# exit and data/mot17/train is not written (built in the temporary directory, moved at the end).
# Refuses if data/mot17/train exists. Prints the archive's sha256 and each sequence's gt.txt sha256
# (for data_manifest/README.md).
# Usage: scripts/mot17_prepare.sh   (no arguments)
set -euo pipefail
cd "$(dirname "$0")/.."
[ $# -eq 0 ] || { echo "usage: scripts/mot17_prepare.sh (no arguments)" >&2; exit 2; }
ZIP=data/raw/mot17/MOT17.zip
OUT=data/mot17/train
SEQS="MOT17-02 MOT17-04 MOT17-05 MOT17-09 MOT17-10 MOT17-11 MOT17-13"
test -f "$ZIP" || { echo "$ZIP missing" >&2; exit 2; }
[ ! -e "$OUT" ] || { echo "$OUT exists; remove it first" >&2; exit 5; }
mkdir -p data/mot17
TMP=$(mktemp -d data/mot17/.prepare.XXXXXX)
trap 'rm -rf "$TMP"' EXIT
echo "archive $ZIP sha256 $(sha256sum "$ZIP" | cut -d' ' -f1)"
unzip -q "$ZIP" 'MOT17/train/*/img1/*' 'MOT17/train/*/gt/gt.txt' 'MOT17/train/*/seqinfo.ini' -d "$TMP/x"
TR=$TMP/x/MOT17/train
WANT=$(for Q in $SEQS; do for V in DPM FRCNN SDP; do echo "$Q-$V"; done; done | LC_ALL=C sort | tr '\n' ' ')
GOT=$(ls "$TR" | LC_ALL=C sort | tr '\n' ' ')
[ "$GOT" = "$WANT" ] || { echo "train sequences in $ZIP: '$GOT', expected '$WANT'" >&2; exit 4; }
listing() { # $1 copy dir: sha256 of gt/gt.txt and every img1 file, names relative to the copy
  (cd "$1" && { echo gt/gt.txt; ls img1 | LC_ALL=C sort | sed 's|^|img1/|'; } | xargs -d '\n' sha256sum)
}
mkdir -p "$TMP/train"
for Q in $SEQS; do
  F=$TR/$Q-FRCNN
  listing "$F" > "$TMP/$Q-FRCNN.sha"
  for V in DPM SDP; do
    listing "$TR/$Q-$V" > "$TMP/$Q-$V.sha"
    cmp -s "$TMP/$Q-FRCNN.sha" "$TMP/$Q-$V.sha" \
      || { echo "$Q: $V copy differs from FRCNN (img1 names or sha256 of img1 / gt.txt)" >&2; exit 3; }
  done
  N=$(ls "$F/img1" | wc -l)
  L=$(tr -d '\r' < "$F/seqinfo.ini" | sed -n 's/^seqLength=//p')
  [ "$N" -gt 0 ] && [ "$N" = "$L" ] || { echo "$Q: $N img1 files, seqLength '$L'" >&2; exit 4; }
  D=$TMP/train/$Q
  mkdir -p "$D/gt"
  mv "$F/img1" "$D/img1"
  mv "$F/gt/gt.txt" "$D/gt/gt.txt"
  sed "s/^name=$Q-FRCNN\(\r\{0,1\}\)$/name=$Q\1/" "$F/seqinfo.ini" > "$D/seqinfo.ini"
  [ "$(tr -d '\r' < "$D/seqinfo.ini" | grep -c '^name=')" -eq 1 ] && tr -d '\r' < "$D/seqinfo.ini" | grep -qx "name=$Q" \
    || { echo "$Q: seqinfo.ini name not rewritten to $Q" >&2; exit 4; }
  echo "$Q: three copies equal ($N img1 files + gt.txt); gt.txt sha256 $(sha256sum "$D/gt/gt.txt" | cut -d' ' -f1)"
done
mv "$TMP/train" "$OUT"
echo "mot17_prepare: $OUT written (7 sequences, FRCNN copy)"
