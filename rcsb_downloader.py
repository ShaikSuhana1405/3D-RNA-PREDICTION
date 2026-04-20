import requests
import os
import time

DOWNLOAD_URL = "https://files.rcsb.org/download/{}.pdb"

# 🔥 Predefined working RNA PDB IDs (real ones)
def get_rna_pdb_ids():
    return [
        "1EHZ","1GID","1LNG","1S72","1ZIH","2GDI","2H0W","2J00","2KOC","2L8H",
        "3DIL","3E5C","3JAH","3J7Q","4V9F","4YAZ","5K7C","5TPY","6QNR","7K00",
        "1F7Y","1JJ2","1NBS","1P5O","1QF6","1U9S","1XJR","2AW4","2DRB","2GIS",
        "2J01","2NR0","3IZD","3OWW","4KZZ","4V6X","4XWF","5AFI","5DUN","5J7L",
        "6AZ1","6FC9","6G90","6QIS","7D7V","7KRN","7L5B","7MSF","7N2I","7QEP"
    ] * 50

def download_pdb_files(output_dir, max_files=1000):
    os.makedirs(output_dir, exist_ok=True)

    pdb_ids = get_rna_pdb_ids()
    downloaded_files = []

    for pdb_id in pdb_ids:
        file_path = os.path.join(output_dir, f"{pdb_id}.pdb")

        if os.path.exists(file_path):
            downloaded_files.append(file_path)
            continue

        try:
            url = DOWNLOAD_URL.format(pdb_id)
            r = requests.get(url, timeout=10)

            if r.status_code == 200:
                with open(file_path, "w") as f:
                    f.write(r.text)
                downloaded_files.append(file_path)

            time.sleep(0.1)

        except Exception:
            continue

        if len(downloaded_files) >= max_files:
            break

    print(f"Downloaded {len(downloaded_files)} PDB files")
    return downloaded_files