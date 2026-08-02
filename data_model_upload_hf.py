import argparse
from huggingface_hub import HfApi

def upload_to_huggingface(local_path, repo_id, repo_type):
    """
    Efficiently upload local folder to Hugging Face
    :param local_path: Absolute path to local model or data
    :param repo_id: Repo name on HF, format: "username/repo-name"
    :param repo_type: "model" or "dataset"
    """
    api = HfApi()
    
    print(f"Creating {repo_type} repo on Hugging Face: {repo_id} ...")
    # Create repo if it doesn't exist, skip if it does
    api.create_repo(repo_id=repo_id, repo_type=repo_type, exist_ok=True)
    
    print(f"Starting upload from {local_path} to {repo_id} (this may take some time)...")
    # Upload entire folder directly to avoid OOM
    api.upload_folder(
        folder_path=local_path,
        repo_id=repo_id,
        repo_type=repo_type,
    )
    
    url = f"https://huggingface.co/{'datasets/' if repo_type=='dataset' else ''}{repo_id}"
    print(f"✅ Upload successful! You can access it here: {url}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="One-click upload local model or data to Hugging Face")
    parser.add_argument("--local_path", type=str, required=True, help="Absolute path to local file or directory")
    parser.add_argument("--repo_id", type=str, required=True, help="HF Repo ID (e.g.: username/my-model)")
    parser.add_argument("--repo_type", type=str, choices=["model", "dataset"], default="model", help="Upload type (model or dataset)")
    
    args = parser.parse_args()
    upload_to_huggingface(args.local_path, args.repo_id, args.repo_type)