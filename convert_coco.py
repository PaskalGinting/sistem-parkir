import os
import json
import cv2

# =========================
# PATH DATASET
# =========================
DATASET_DIR = "dataset"

# gunakan VALID bukan VAL
SPLITS = ["train", "val", "test"]

# =========================
# OUTPUT FOLDER
# =========================
OUTPUT_DIR = "classification_dataset"

# kategori
classes = {
    1: "Empty",
    2: "Occupied"
}

# =========================
# PROCESS DATASET
# =========================
for split in SPLITS:

    print(f"\nProcessing {split}...")

    folder = os.path.join(DATASET_DIR, split)

    json_path = os.path.join(folder, "_annotations.coco.json")

    # cek file json
    if not os.path.exists(json_path):
        print(f"JSON tidak ditemukan: {json_path}")
        continue

    # load json
    with open(json_path, "r") as f:
        coco = json.load(f)

    # buat folder output
    for cls in classes.values():
        os.makedirs(
            os.path.join(OUTPUT_DIR, split, cls),
            exist_ok=True
        )

    # mapping image_id -> filename
    image_map = {}

    for img in coco["images"]:
        image_map[img["id"]] = img["file_name"]

    # =========================
    # LIMIT DATA (optional)
    # =========================
    MAX_DATA = 10000

    # =========================
    # PROCESS ANNOTATIONS
    # =========================
    for i, ann in enumerate(coco["annotations"]):

        if i >= MAX_DATA:
            break

        if i % 100 == 0:
            print(f"Processed {i} annotations...")

        image_id = ann["image_id"]
        category_id = ann["category_id"]

        # skip category tidak dikenal
        if category_id not in classes:
            continue

        label = classes[category_id]

        # ambil nama file
        filename = image_map[image_id]

        # path gambar
        image_path = os.path.join(folder, filename)

        # baca gambar
        image = cv2.imread(image_path)

        # cek gambar gagal dibaca
        if image is None:
            print(f"Gagal baca gambar: {image_path}")
            continue

        # bbox
        x, y, w, h = ann["bbox"]

        x = int(x)
        y = int(y)
        w = int(w)
        h = int(h)

        # crop
        crop = image[y:y+h, x:x+w]

        # cek crop kosong
        if crop.size == 0:
            continue

        # resize
        crop = cv2.resize(crop, (224, 224))

        # nama file output
        save_name = f"{image_id}_{ann['id']}.jpg"

        save_path = os.path.join(
            OUTPUT_DIR,
            split,
            label,
            save_name
        )

        # simpan
        cv2.imwrite(save_path, crop)

print("\nConversion selesai!")