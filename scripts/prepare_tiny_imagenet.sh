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

URL="${TINYIMAGENET_URL:-http://cs231n.stanford.edu/tiny-imagenet-200.zip}"
ZIP="tiny-imagenet-200.zip"

if [ ! -f "$ZIP" ] && [ ! -d tiny-imagenet-200/train ] && [ ! -d train ]; then
    echo "Downloading TinyImageNet from $URL"
    if command -v wget >/dev/null 2>&1; then
        wget -c "$URL" -O "$ZIP"
    elif command -v curl >/dev/null 2>&1; then
        curl -L "$URL" -o "$ZIP"
    else
        echo "Error: neither wget nor curl is available." >&2
        exit 1
    fi
fi

# The official archive contains a top-level `tiny-imagenet-200/` directory, while some
# mirrors (e.g. Hugging Face's tin.zip) extract train/ and val/ directly into DATA_ROOT.
if [ ! -d tiny-imagenet-200 ] && [ ! -d train ]; then
    if [ ! -f "$ZIP" ]; then
        echo "Error: dataset is not extracted and $ZIP is missing." >&2
        exit 1
    fi
    if ! command -v unzip >/dev/null 2>&1; then
        echo "Error: unzip is required to extract $ZIP." >&2
        exit 1
    fi
    unzip -q "$ZIP"
fi

if [ -d tiny-imagenet-200 ]; then
    DATASET_ROOT="tiny-imagenet-200"
else
    DATASET_ROOT="."
fi
export TINYIMAGENET_ROOT="$DATASET_ROOT"

if [ -n "${PYTHON:-}" ]; then
    PYTHON_BIN="$PYTHON"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
else
    PYTHON_BIN="python"
fi

# The official splits are not ImageFolder-ready:
#   train/<class>/images/<image>.JPEG
#   val/images/<image>.JPEG  +  val/val_annotations.txt
# Flatten the training classes and move each validation image into its class folder.
"$PYTHON_BIN" - <<'PY'
import os
import shutil

root = os.environ.get('TINYIMAGENET_ROOT', 'tiny-imagenet-200')
train_dir = os.path.join(root, 'train')
val_dir = os.path.join(root, 'val')

if not os.path.isdir(train_dir) or not os.path.isdir(val_dir):
    raise SystemExit(f'Could not find train/ and val/ under {os.path.abspath(root)}')

flattened = 0
for class_name in sorted(os.listdir(train_dir)):
    class_dir = os.path.join(train_dir, class_name)
    images_dir = os.path.join(class_dir, 'images')
    if not os.path.isdir(images_dir):
        continue
    for fname in sorted(os.listdir(images_dir)):
        src = os.path.join(images_dir, fname)
        if os.path.isfile(src):
            shutil.move(src, os.path.join(class_dir, fname))
    shutil.rmtree(images_dir, ignore_errors=True)
    flattened += 1
print(f'Flattened {flattened} training class folders.')

images_dir = os.path.join(val_dir, 'images')
anno_file = os.path.join(val_dir, 'val_annotations.txt')
if os.path.isdir(images_dir):
    if not os.path.isfile(anno_file):
        raise SystemExit(f'Missing {anno_file}; cannot reorganize the validation split.')
    with open(anno_file) as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) < 2:
                continue
            image_name, class_name = parts[0], parts[1]
            class_dir = os.path.join(val_dir, class_name)
            os.makedirs(class_dir, exist_ok=True)
            src = os.path.join(images_dir, image_name)
            if os.path.exists(src):
                shutil.move(src, os.path.join(class_dir, image_name))
    shutil.rmtree(images_dir, ignore_errors=True)
    print('Reorganized validation split into class folders.')
else:
    print('Validation split already prepared, nothing to do.')

image_exts = ('.jpeg', '.jpg', '.png')
def count_images(split):
    total = 0
    for _, _, files in os.walk(os.path.join(root, split)):
        total += sum(1 for name in files if name.lower().endswith(image_exts))
    return total

train_images = count_images('train')
val_images = count_images('val')
print(f'Found {train_images} training images and {val_images} validation images.')
if train_images != 100000:
    print(f'WARNING: expected 100000 training images, found {train_images}.')
if val_images != 10000:
    print(f'WARNING: expected 10000 validation images, found {val_images}.')
PY

echo "Done. Dataset root: $(cd "$DATASET_ROOT" && pwd)"
