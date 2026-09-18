#!/usr/bin/env python3
"""Download the source parquet, its image URLs, and a successful-only parquet."""
from __future__ import annotations

import argparse
import asyncio
import io
import json
import logging
from pathlib import Path

import aiohttp
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image
import os
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

logger = logging.getLogger(__name__)


def _save_image(data: bytes, path: Path, max_side: int, min_side: int) -> bool:
    try:
        image = Image.open(io.BytesIO(data)).convert("RGB")
        if min(image.size) < min_side:
            return False
        if max(image.size) > max_side:
            image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        image.save(path, format="JPEG", quality=92)
        return True
    except Exception:
        return False


def _load_successes(index_path: Path, images_dir: Path) -> dict[str, dict]:
    if not index_path.exists():
        logger.info("No existing download index found at %s", index_path)
        return {}
    successes = {}
    with index_path.open() as index_file:
        for line in index_file:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                logger.info("Ignoring malformed line in download index: %s", index_path)
                continue
            if (images_dir / f"{row['key']}.jpg").is_file():
                successes[row["key"]] = row
    logger.info("Found %d existing successful image downloads", len(successes))
    return successes


async def _download_images(
    candidates: pd.DataFrame,
    images_dir: Path,
    index_path: Path,
    concurrency: int,
    timeout: int,
    max_side: int,
    min_side: int,
    max_images: int | None,
) -> dict[str, dict]:
    images_dir.mkdir(parents=True, exist_ok=True)
    successes = _load_successes(index_path, images_dir)
    if max_images is not None:
        candidates = candidates.head(max_images)
    pending = [row for row in candidates.itertuples(index=False)
               if str(row.key) not in successes]
    logger.info("Preparing %d image URL downloads; %d already complete", len(pending), len(successes))
    queue: asyncio.Queue = asyncio.Queue()
    for row in pending:
        queue.put_nowait(row)

    lock = asyncio.Lock()
    index_file = index_path.open("a")
    connector = aiohttp.TCPConnector(limit=0, resolver=aiohttp.resolver.AsyncResolver())
    request_timeout = aiohttp.ClientTimeout(total=timeout)
    headers = {"User-Agent": "Mozilla/5.0"}
    stats = {"attempted": 0, "successful": 0, "http_failed": 0, "invalid": 0, "errors": 0}
    progress = tqdm(total=len(pending), desc="Downloading images", unit="image")

    async def worker(session: aiohttp.ClientSession) -> None:
        while True:
            try:
                row = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            try:
                async with session.get(row.url, timeout=request_timeout) as response:
                    if response.status != 200:
                        stats["http_failed"] += 1
                        logger.info("Image failed with HTTP %s: key=%s url=%s", response.status, row.key, row.url)
                        continue
                    data = await response.read()
                key = str(row.key)
                image_path = images_dir / f"{key}.jpg"
                loop = asyncio.get_running_loop()
                ok = await asyncio.wait_for(
                    loop.run_in_executor(None, _save_image, data, image_path, max_side, min_side),
                    timeout=timeout,
                )
                if not ok:
                    stats["invalid"] += 1
                    logger.info("Image rejected during decode or validation: key=%s url=%s", key, row.url)
                    continue
                record = {
                    "key": key,
                    "url": row.url,
                    "image_path": str(image_path.relative_to(images_dir.parent)),
                }
                async with lock:
                    successes[key] = record
                    index_file.write(json.dumps(record) + "\n")
                    index_file.flush()
                    stats["successful"] += 1
                    logger.info("Image downloaded: key=%s", key)
            except Exception as error:
                stats["errors"] += 1
                logger.info("Image download error: key=%s url=%s error=%s", row.key, row.url, error)
            finally:
                stats["attempted"] += 1
                progress.update(1)
                continue

    async with aiohttp.ClientSession(
        connector=connector, headers=headers
    ) as session:
        await asyncio.gather(*(worker(session) for _ in range(concurrency)))
    index_file.close()
    progress.close()
    logger.info("Image download summary: %s", stats)
    return successes


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download a Hugging Face source parquet and retain rows with valid images."
    )
    parser.add_argument("--out", type=Path, default=Path("./recaption-data"))
    parser.add_argument("--repo-id", default="guangyil/laion-coco-aesthetic")
    parser.add_argument("--filename", default="laion-coco_v3_filter.parquet")
    parser.add_argument("--concurrency", type=int, default=800)
    parser.add_argument("--timeout", type=int, default=10)
    parser.add_argument("--max-side", type=int, default=1500)
    parser.add_argument("--min-side", type=int, default=32)
    parser.add_argument("--max-images", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    
    OUT_DIR = os.getenv("RECAPTION_OUT", str(args.out))
    out_dir = Path(OUT_DIR)
    log_dir = out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(log_dir / "download.log"), logging.StreamHandler()],
    )
    source_dir = out_dir / "source"
    images_dir = out_dir / "images"
    source_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Starting download: output=%s repo=%s filename=%s", out_dir, args.repo_id, args.filename)
    print(f"[1/3] downloading source parquet: {args.repo_id}/{args.filename}")
    logger.info("Downloading source parquet from Hugging Face")
    source_path = Path(hf_hub_download(
        repo_id=args.repo_id,
        repo_type="dataset",
        filename=args.filename,
        local_dir=str(source_dir),
    ))
    logger.info("Source parquet available at %s", source_path)
    source_columns = ["key", "url", "caption", "sha256"]
    logger.info("Reading source columns: %s", source_columns)
    source = pq.read_table(source_path, columns=source_columns).to_pandas()
    source = source.drop_duplicates(subset=["url"]).drop_duplicates(subset=["sha256"])
    source = source.sort_values("sha256", kind="stable").reset_index(drop=True)
    if args.max_images is not None:
        source = source.head(args.max_images)
    print(f"  source candidates: {len(source):,}")
    logger.info("Loaded %d deduplicated source candidates from %s", len(source), source_path)

    print("[2/3] downloading candidate images")
    successes = asyncio.run(_download_images(
        source, images_dir, images_dir / "index.jsonl", args.concurrency, args.timeout,
        args.max_side, args.min_side, args.max_images,
    ))

    successful_keys = set(successes)
    filtered = source[source["key"].astype(str).isin(successful_keys)].copy()
    filtered["image_path"] = filtered["key"].map(
        lambda key: str((images_dir / f"{key}.jpg").relative_to(out_dir))
    )
    filtered_path = source_dir / "downloaded_images.parquet"
    filtered.to_parquet(filtered_path, index=False)
    print(f"[3/3] wrote {len(filtered):,}/{len(source):,} rows to {filtered_path}")
    logger.info("Wrote filtered parquet: %d/%d rows at %s", len(filtered), len(source), filtered_path)
    logger.info("Download completed")


if __name__ == "__main__":
    main()