#!/usr/bin/env bash
# Download and prepare TinyImageNet-200 in ImageFolder layout.
#
# Usage:
#   bash scripts/prepare_tiny_imagenet.sh [DATA_ROOT]
#
# Default DATA_ROOT is ./data. The final dataset lives in
#   $DATA_ROOT/tiny-imagenet-200/{train,val}/<class>/<image>.JPEG
set -euo pipefail

DATA_ROOT="${1:-./data}"
mkdir -p "$DATA_ROOT"
cd "$DATA_ROOT"

URL="http://cs231n.stanford.edu/tiny-imagenet-200.zip"
ZIP="tiny-imagenet-200.zip"

if [ ! -f "$ZIP" ]; then
    echo "Downloading TinyImageNet from $URL"
    if command -v wget >/dev/null 2>&1; then
        wget -c "$URL" -O "$ZIP"
    else
        curl -L "$URL" -o "$ZIP"
    fi
fi

if [ ! -d tiny-imagenet-200 ]; then
    unzip -q "$ZIP"
fi

# The official validation split stores every image in val/images and maps
# image -> class in val/val_annotations.txt. ImageFolder needs class folders.
python - <<'PY'
import os
import shutil

val_dir = os.path.join('tiny-imagenet-200', 'val')
images_dir = os.path.join(val_dir, 'images')
anno_file = os.path.join(val_dir, 'val_annotations.txt')
if os.path.isdir(images_dir) and os.path.isfile(anno_file):
    with open(anno_file) as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) < 2:
                continue
            image_name, class_name = parts[0], parts[1]
            class_dir = os.path.join(val_dir, class_name)
            os.makedirs(class_dir, exist_ok=True)
            src = os.path.join(images_dir, image_name)
            dst = os.path.join(class_dir, image_name)
            if os.path.exists(src):
                shutil.move(src, dst)
    shutil.rmtree(images_dir, ignore_errors=True)
    print('Reorganized validation split into class folders.')
else:
    print('Validation split already prepared, nothing to do.')
PY

echo "Done. Dataset root: $(pwd)/tiny-imagenet-200"
