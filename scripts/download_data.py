import os
import time
import requests
import pandas as pd
from tqdm import tqdm
from datasets import load_dataset, Dataset, DatasetDict

def download_with_resume(url, filepath):
    while True:
        downloaded_bytes = os.path.getsize(filepath) if os.path.exists(filepath) else 0
        try:
            response = requests.head(url, timeout=10)
            total_size = int(response.headers.get('content-length', 0))
        except Exception as e:
            print(f"Failed to fetch header: {e}. Retrying in 3 seconds...")
            time.sleep(3)
            continue

        if total_size > 0 and downloaded_bytes >= total_size:
            print(f"{filepath} already fully downloaded ({total_size} bytes).")
            return

        headers = {'Range': f'bytes={downloaded_bytes}-'}
        mode = 'ab' if downloaded_bytes > 0 else 'wb'
        print(f"Downloading/Resuming {filepath} from {downloaded_bytes} / {total_size} bytes...")

        try:
            with requests.get(url, headers=headers, stream=True, timeout=10) as r:
                r.raise_for_status()
                with open(filepath, mode) as f, tqdm(
                    total=total_size, initial=downloaded_bytes, unit='B', unit_scale=True, desc=os.path.basename(filepath)
                ) as pbar:
                    for chunk in r.iter_content(chunk_size=1024*1024):
                        if chunk:
                            f.write(chunk)
                            downloaded_bytes += len(chunk)
                            pbar.update(len(chunk))
            
            if downloaded_bytes >= total_size:
                print(f"Successfully downloaded {filepath}")
                return
        except Exception as e:
            print(f"\nConnection interrupted ({e}). Reconnecting in 3 seconds...")
            time.sleep(3)

def main():
    print("Downloading raw Parquet files directly with robust resume capability...")
    # Use the official HF endpoint (override via HF_ENDPOINT env if you need a mirror).
    ep = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    urls = [
        f"{ep}/datasets/siyanzhao/Openthoughts_math_30k_opsd/resolve/main/data/train-00000-of-00002.parquet",
        f"{ep}/datasets/siyanzhao/Openthoughts_math_30k_opsd/resolve/main/data/train-00001-of-00002.parquet"
    ]

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_dir = os.environ.get("RAW_DIR", os.path.join(repo, "data_raw"))
    os.makedirs(raw_dir, exist_ok=True)
    
    local_files = []
    for url in urls:
        filename = os.path.basename(url)
        filepath = os.path.join(raw_dir, filename)
        download_with_resume(url, filepath)
        local_files.append(filepath)
        
    print("Converting Parquet files to Hugging Face Dataset format...")
    dfs = [pd.read_parquet(f) for f in local_files]
    df = pd.concat(dfs, ignore_index=True)
    dataset = DatasetDict({"train": Dataset.from_pandas(df)})
    
    output_dir = os.environ.get("DATA_DIR", os.path.join(repo, "data"))
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Saving dataset to {output_dir}...")
    dataset.save_to_disk(output_dir)
    print("Done! Dataset downloaded and saved successfully.")

if __name__ == "__main__":
    main()