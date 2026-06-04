"""
prepare_dataset.py
Fungsi: Baca COCO JSON, crop setiap bbox slot parkir,
        simpan ke folder dataset/Empty/ dan dataset/Occupied/
"""
import json
import os
import zipfile
from PIL import Image
import io
from pathlib import Path
from sklearn.model_selection import train_test_split
import shutil

# ── Konfigurasi ─────────────────────────────────────────────────
ZIP_PATH   = "valid.zip"       
OUTPUT_DIR = "dataset"          
IMG_SIZE   = (224, 224)
RANDOM_SEED = 42

CAT_MAP = {
    1: "Empty",
    2: "Occupied"
}

def crop_and_save(zip_path: str, output_dir: str):
    """Baca ZIP, crop tiap bbox, simpan ke folder per kelas."""
    # Buat folder output
    for split in ["train", "val", "test"]:
        for cls in ["Empty", "Occupied"]:
            Path(f"{output_dir}/{split}/{cls}").mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, 'r') as zf:
        # Baca annotations
        with zf.open("_annotations.coco.json") as f:
            coco = json.load(f)

        # Buat mapping image_id → filename
        id_to_file = {img["id"]: img["file_name"] for img in coco["images"]}

        # Kelompokkan anotasi per image
        from collections import defaultdict
        ann_per_image = defaultdict(list)
        for ann in coco["annotations"]:
            if ann["category_id"] in CAT_MAP:  # skip category 0 (parent)
                ann_per_image[ann["image_id"]].append(ann)

        # Kumpulkan semua crop (image_id, ann_id) untuk di-split
        all_crops = []
        for image_id, anns in ann_per_image.items():
            for ann in anns:
                all_crops.append((image_id, ann))

        print(f"Total crop: {len(all_crops)}")

        # Split: 70% train, 15% val, 15% test
        train_crops, temp_crops = train_test_split(
            all_crops, test_size=0.30, random_state=RANDOM_SEED
        )
        val_crops, test_crops = train_test_split(
            temp_crops, test_size=0.50, random_state=RANDOM_SEED
        )

        split_map = {
            "train": train_crops,
            "val":   val_crops,
            "test":  test_crops
        }

        # Cache gambar yang sudah dibuka (hemat I/O)
        img_cache = {}

        for split_name, crops in split_map.items():
            print(f"Memproses {split_name}: {len(crops)} crop...")
            for image_id, ann in crops:
                filename = id_to_file[image_id]
                cls_name = CAT_MAP[ann["category_id"]]

                # Load gambar dari ZIP (cache agar tidak buka berulang)
                if image_id not in img_cache:
                    with zf.open(filename) as imgf:
                        img = Image.open(io.BytesIO(imgf.read())).convert("RGB")
                    img_cache[image_id] = img
                    # Jaga memori: hapus cache kalau terlalu besar
                    if len(img_cache) > 50:
                        oldest = next(iter(img_cache))
                        del img_cache[oldest]

                img = img_cache[image_id]
                x, y, w, h = ann["bbox"]
                # Pastikan bbox tidak keluar batas gambar
                x1 = max(0, int(x))
                y1 = max(0, int(y))
                x2 = min(img.width,  int(x + w))
                y2 = min(img.height, int(y + h))

                crop = img.crop((x1, y1, x2, y2))
                crop = crop.resize(IMG_SIZE, Image.LANCZOS)

                out_path = f"{output_dir}/{split_name}/{cls_name}/{ann['id']}.jpg"
                crop.save(out_path, "JPEG", quality=90)
                
    print("✅ Dataset siap!")
    # Ringkasan
    for split in ["train", "val", "test"]:
        for cls in ["Empty", "Occupied"]:
            count = len(list(Path(f"{output_dir}/{split}/{cls}").glob("*.jpg")))
            print(f"  {split}/{cls}: {count} gambar")


if __name__ == "__main__":
    crop_and_save(ZIP_PATH, OUTPUT_DIR)