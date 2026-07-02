import argparse
import sys
import logging
from pathlib import Path
from okf_converter.parser import extract_text
from okf_converter.generator import generate_okf_documents

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S"
)
logger = logging.getLogger("okf_converter")


def process_file(file_path: Path, output_dir: Path) -> int:
    """Processes a single file: extracts text, sends to LLM, and writes OKF documents."""
    logger.info(f"Processing source file: {file_path.name}")
    try:
        # Extract text programmatically
        raw_text = extract_text(file_path)
        if not raw_text.strip():
            logger.warning(f"No text extracted from {file_path.name}. Skipping.")
            return 0

        # Generate OKF files using OpenRouter LLM
        okf_docs = generate_okf_documents(raw_text, file_path.name)
        if not okf_docs:
            logger.warning(f"No OKF documents generated for {file_path.name}.")
            return 0

        # Save each OKF document in the output directory
        saved_count = 0
        for doc in okf_docs:
            filename = doc.get("filename", "")
            content = doc.get("content", "")
            if not filename or not content:
                continue

            # Ensure relative paths are clean and write to target
            target_path = output_dir / filename
            target_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(target_path, "w", encoding="utf-8") as f:
                f.write(content)
            
            logger.info(f"  -> Saved OKF document: {filename}")
            saved_count += 1

        return saved_count
    except Exception as e:
        logger.error(f"Error processing file {file_path.name}: {e}")
        return 0


def main():
    parser = argparse.ArgumentParser(description="Universal Open Knowledge Format (OKF) Converter")
    parser.add_argument(
        "--input", 
        type=str, 
        required=True,
        help="Path to input directory or file containing .docx, .pdf, .md, or .txt documents."
    )
    parser.add_argument(
        "--output", 
        type=str, 
        default=str(Path(__file__).resolve().parent / "output"),
        help="Directory where generated OKF documents will be written."
    )
    args = parser.parse_args()

    input_path = Path(args.input).resolve()
    output_dir = Path(args.output).resolve()

    if not input_path.exists():
        logger.error(f"Input path does not exist: {input_path}")
        sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Starting OKF Universal Converter...")
    logger.info(f"Input: {input_path}")
    logger.info(f"Output: {output_dir}")

    files_to_process = []
    if input_path.is_file():
        files_to_process.append(input_path)
    else:
        # Scan for supported extensions
        for path in input_path.rglob("*"):
            if path.is_file() and path.suffix.lower() in (".txt", ".md", ".pdf", ".docx"):
                # Avoid processing anything inside our own output folder if it resides in the input directory
                if output_dir in path.parents or path.parent == output_dir:
                    continue
                files_to_process.append(path)

    if not files_to_process:
        logger.warning("No supported files found to process.")
        sys.exit(0)

    logger.info(f"Found {len(files_to_process)} source files to convert.")

    total_generated = 0
    for file_path in files_to_process:
        generated = process_file(file_path, output_dir)
        total_generated += generated

    logger.info("=========================================")
    logger.info("Conversion Summary:")
    logger.info(f"  Source files processed: {len(files_to_process)}")
    logger.info(f"  OKF files generated:    {total_generated}")
    logger.info(f"  Saved in directory:     {output_dir}")
    logger.info("=========================================")


if __name__ == "__main__":
    main()
