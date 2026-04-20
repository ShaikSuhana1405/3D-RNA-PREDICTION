import os
import json
from multiprocessing import Pool, cpu_count

from rcsb_downloader import download_pdb_files
from pdb_processor import process_pdb_file
from hdf5_store import HDF5Store
from sliding_window import generate_windows

DATA_DIR = "data"
CHECKPOINT_FILE = "checkpoint.json"

BATCH_SIZE = 100


# ----------------------------
# Checkpoint Handling
# ----------------------------
def load_checkpoint():
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, "r") as f:
            return json.load(f)
    return {"processed": 0}


def save_checkpoint(count):
    with open(CHECKPOINT_FILE, "w") as f:
        json.dump({"processed": count}, f)


# ----------------------------
# Main Pipeline
# ----------------------------
def run_pipeline(target_samples=3000):
    os.makedirs(DATA_DIR, exist_ok=True)

    print("Downloading PDB files...")
    pdb_files = download_pdb_files(DATA_DIR, target_samples * 2)

    # 🔥 IMPORTANT: reset checkpoint if dataset is fresh
    checkpoint = load_checkpoint()
    processed_count = checkpoint["processed"]

    store = HDF5Store("rna_dataset.h5")

    print("Processing files...")

    for i in range(processed_count, len(pdb_files), BATCH_SIZE):
        batch = pdb_files[i:i + BATCH_SIZE]

        # Parallel processing
        with Pool(cpu_count()) as p:
            results = p.map(process_pdb_file, batch)

        valid_results = [r for r in results if r is not None]

        for sample in valid_results:
            windows = generate_windows(
                sample["sequence"],
                sample["coords"],
                window_size=50,
                step=10
            )

            for w in windows:
                store.add_sample(w)

                if store.count >= target_samples:
                    break

            if store.count >= target_samples:
                break

        # ✅ FIXED INDENTATION
        processed_count = i + len(batch)
        save_checkpoint(processed_count)

        print(f"Processed files: {processed_count} | Total samples: {store.count}")

        if store.count >= target_samples:
            break

    store.close()
    print("✅ Pipeline complete!")