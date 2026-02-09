import requests
import os
import zipfile
from tqdm import tqdm
from PIL import Image
import shutil
import random

def download_and_unzip(url, output_folder):
    # Create output directory
    os.makedirs(output_folder, exist_ok=True)

    # Determine filename
    filename = url.split("/")[-1]
    zip_path = os.path.join(output_folder, filename)

    # ---- DOWNLOAD ----
    print(f"Downloading from:\n{url}")
    print(f"Saving to: {zip_path}")

    response = requests.get(url, stream=True)
    response.raise_for_status()

    total_size = int(response.headers.get("content-length", 0))
    block_size = 1024

    with open(zip_path, "wb") as file, tqdm(
        total=total_size, unit="iB", unit_scale=True
    ) as progress:
        for chunk in response.iter_content(block_size):
            file.write(chunk)
            progress.update(len(chunk))

    print("✔ Download complete.")

    # ---- UNZIP ----
    print("Unzipping files...")

    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(output_folder)

    print("✔ Unzip complete.")
    print("Extracted to:", output_folder)

    return output_folder


def remove_corrupted_images(folder):
    removed = 0

    for category in ["Cat", "Dog"]:
        path = os.path.join(folder, category)
        for filename in os.listdir(path):
            file_path = os.path.join(path, filename)

            try:
                img = Image.open(file_path)
                img.verify()   # verifies if image is valid but does not load fully
            except:
                print("Removing corrupted image:", file_path)
                os.remove(file_path)
                removed += 1

    print(f"✔ Done. Removed {removed} corrupted images.")
    

def download_and_prepare_dataset(root_dir, output_dir, train_ratio=0.8, val_ratio=0.1):
    """
    Splits dataset into train, val, test folders.
    
    root_dir: folder containing categories (e.g., Cat/, Dog/)
    """
    # Create output folders
    for split in ["train", "val", "test"]:
        split_path = os.path.join(output_dir, split)
        os.makedirs(split_path, exist_ok=True)

    categories = os.listdir(root_dir)

    for category in categories:
        category_path = os.path.join(root_dir, category)
        if not os.path.isdir(category_path):
            continue

        images = [
            f for f in os.listdir(category_path)
            if os.path.isfile(os.path.join(category_path, f))
        ]
        random.shuffle(images)

        n = len(images)
        train_end = int(n * train_ratio)
        val_end = train_end + int(n * val_ratio)

        splits = {
            "train": images[:train_end],
            "val": images[train_end:val_end],
            "test": images[val_end:]
        }

        for split_name, split_files in splits.items():
            dest_dir = os.path.join(output_dir, split_name, category)
            os.makedirs(dest_dir, exist_ok=True)

            for img in split_files:
                src = os.path.join(category_path, img)
                dst = os.path.join(dest_dir, img)
                shutil.copy2(src, dst)

        print(f"✔ Category '{category}' split: {n} images")

    print("🎉 Dataset split completed successfully.")
