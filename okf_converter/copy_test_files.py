import shutil
import os
from pathlib import Path

def main():
    base_dir = Path(__file__).resolve().parent.parent
    test_input_dir = base_dir / "okf_converter" / "test_input"
    
    # Create test input directory
    test_input_dir.mkdir(parents=True, exist_ok=True)
    print(f"Created directory: {test_input_dir}")
    
    # Define files to copy
    files_to_copy = [
        (base_dir / "OKF_Introduction.docx", test_input_dir / "OKF_Introduction.docx"),
        (base_dir / "data" / "documents" / "event.txt", test_input_dir / "event.txt"),
        (base_dir / "data" / "documents" / "ABC University Campus Information.pdf", test_input_dir / "ABC University Campus Information.pdf")
    ]
    
    # Copy files
    for src, dst in files_to_copy:
        if src.exists():
            try:
                shutil.copy(src, dst)
                print(f"Copied: {src.name} -> {dst.name}")
            except Exception as e:
                print(f"Failed to copy {src.name}: {e}")
        else:
            print(f"Source file not found: {src}")

if __name__ == "__main__":
    main()
