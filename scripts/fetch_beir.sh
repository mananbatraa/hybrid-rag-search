#!/usr/bin/env bash
# Download a BEIR dataset (default: scifact) into data/beir/<name>.
set -euo pipefail
name="${1:-scifact}"
dest="data/beir"
mkdir -p "$dest"
if [ -f "$dest/$name/corpus.jsonl" ]; then
  echo "$dest/$name already present"; exit 0
fi
url="https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/${name}.zip"
curl -fsSL --retry 4 --retry-delay 5 -o "$dest/$name.zip" "$url"
unzip -q -o "$dest/$name.zip" -d "$dest"
rm "$dest/$name.zip"
wc -l "$dest/$name/corpus.jsonl" "$dest/$name/queries.jsonl" "$dest/$name/qrels/test.tsv"
