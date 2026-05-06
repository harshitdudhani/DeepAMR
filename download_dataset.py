"""
Download RadioML 2016.10a Dataset
Tries multiple sources to download the dataset.

Usage:
    python download_dataset.py
"""

import os
import sys
import tarfile
import urllib.request
import ssl
import hashlib


DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
PKL_FILE = os.path.join(DATA_DIR, 'RML2016.10a_dict.pkl')

# Multiple download sources (in order of preference)
DOWNLOAD_URLS = [
    'http://opendata.deepsig.io/datasets/2016.10/RML2016.10a.tar.bz2',
    'https://opendata.deepsig.io/datasets/2016.10/RML2016.10a.tar.bz2',
]


def download_with_progress(url, filepath):
    """Download a file with progress reporting."""
    
    # Disable SSL verification for sources with expired certs
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    
    print(f"  Trying: {url}")
    
    try:
        req = urllib.request.Request(url)
        req.add_header('User-Agent', 'Mozilla/5.0')
        
        response = urllib.request.urlopen(req, context=ctx, timeout=30)
        total_size = response.headers.get('Content-Length')
        
        if total_size:
            total_size = int(total_size)
            print(f"  File size: {total_size / (1024*1024):.1f} MB")
        
        downloaded = 0
        block_size = 8192
        
        with open(filepath, 'wb') as f:
            while True:
                buffer = response.read(block_size)
                if not buffer:
                    break
                downloaded += len(buffer)
                f.write(buffer)
                
                if total_size:
                    percent = (downloaded / total_size) * 100
                    mb_done = downloaded / (1024*1024)
                    mb_total = total_size / (1024*1024)
                    sys.stdout.write(f"\r  Progress: {mb_done:.1f}/{mb_total:.1f} MB ({percent:.1f}%)")
                    sys.stdout.flush()
        
        print(f"\n  Download complete: {filepath}")
        return True
        
    except Exception as e:
        print(f"\n  Failed: {e}")
        if os.path.exists(filepath):
            os.remove(filepath)
        return False


def extract_tar_bz2(archive_path, extract_dir):
    """Extract tar.bz2 archive."""
    print(f"  Extracting {archive_path}...")
    with tarfile.open(archive_path, 'r:bz2') as tar:
        tar.extractall(path=extract_dir)
    print(f"  Extracted to {extract_dir}")


def main():
    print(f"\n{'='*60}")
    print(f"  RadioML 2016.10a Dataset Downloader")
    print(f"{'='*60}\n")
    
    os.makedirs(DATA_DIR, exist_ok=True)
    
    # Check if already exists
    if os.path.exists(PKL_FILE):
        size_mb = os.path.getsize(PKL_FILE) / (1024*1024)
        print(f"[OK] Dataset already exists: {PKL_FILE} ({size_mb:.1f} MB)")
        return
    
    # Check for already downloaded archive
    archive_path = os.path.join(DATA_DIR, 'RML2016.10a.tar.bz2')
    
    if not os.path.exists(archive_path):
        print("[DOWNLOAD] Downloading RadioML 2016.10a dataset...")
        print("  This is ~100 MB, may take a few minutes.\n")
        
        success = False
        for url in DOWNLOAD_URLS:
            success = download_with_progress(url, archive_path)
            if success:
                break
        
        if not success:
            print("\n[ERROR] Could not download from any source.")
            print("Please download manually:")
            print("  1. Go to: https://www.deepsig.ai/datasets")
            print("  2. Download RadioML 2016.10a")
            print(f"  3. Place RML2016.10a_dict.pkl in: {DATA_DIR}")
            print("\n  Or download from Kaggle:")
            print("  https://www.kaggle.com/datasets/mrviswamitrakaushik/radioml-2016-10a")
            return
    
    # Extract
    if os.path.exists(archive_path):
        print("\n[EXTRACT] Extracting archive...")
        try:
            extract_tar_bz2(archive_path, DATA_DIR)
        except Exception as e:
            print(f"  Extraction error: {e}")
            return
    
    # Check for pkl file
    if os.path.exists(PKL_FILE):
        size_mb = os.path.getsize(PKL_FILE) / (1024*1024)
        print(f"\n[SUCCESS] Dataset ready: {PKL_FILE} ({size_mb:.1f} MB)")
    else:
        # Try to find it in subdirectories
        for root, dirs, files in os.walk(DATA_DIR):
            for f in files:
                if f.endswith('.pkl'):
                    src = os.path.join(root, f)
                    print(f"  Found: {src}")
                    if src != PKL_FILE:
                        import shutil
                        shutil.move(src, PKL_FILE)
                        print(f"  Moved to: {PKL_FILE}")
        
        if os.path.exists(PKL_FILE):
            size_mb = os.path.getsize(PKL_FILE) / (1024*1024)
            print(f"\n[SUCCESS] Dataset ready: {PKL_FILE} ({size_mb:.1f} MB)")
        else:
            print(f"\n[ERROR] Could not find .pkl file after extraction.")
            print(f"  Please check {DATA_DIR} and rename the file to RML2016.10a_dict.pkl")
    
    # Verify dataset
    if os.path.exists(PKL_FILE):
        print("\n[VERIFY] Verifying dataset...")
        try:
            import pickle
            import numpy as np
            with open(PKL_FILE, 'rb') as f:
                u = pickle._Unpickler(f)
                u.encoding = 'latin1'
                data = u.load()
            
            mods = sorted(set(k[0] for k in data.keys()))
            snrs = sorted(set(k[1] for k in data.keys()))
            total_samples = sum(v.shape[0] for v in data.values())
            
            print(f"  Modulation types ({len(mods)}): {mods}")
            print(f"  SNR range: {min(snrs)} to {max(snrs)} dB")
            print(f"  Total samples: {total_samples:,}")
            print(f"  Sample shape: {list(data.values())[0].shape[1:]}")
            print("\n  ✅ Dataset verified successfully!")
        except Exception as e:
            print(f"  ⚠ Verification error: {e}")


if __name__ == '__main__':
    main()
