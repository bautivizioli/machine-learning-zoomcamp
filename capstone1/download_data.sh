#!/usr/bin/env bash
# Downloads the resized TrashNet dataset (about 43 MB) into data/trashnet
set -e

cd "$(dirname "$0")"
mkdir -p data

curl -L -o data/dataset-resized.zip \
  https://huggingface.co/datasets/garythung/trashnet/resolve/main/dataset-resized.zip

unzip -q data/dataset-resized.zip -x '__MACOSX/*' -d data/
rm -rf data/trashnet
mv data/dataset-resized data/trashnet
find data/trashnet -name .DS_Store -delete
rm data/dataset-resized.zip

echo "Done. Images per class:"
for d in data/trashnet/*/; do echo "  $(basename "$d"): $(ls "$d" | wc -l)"; done
