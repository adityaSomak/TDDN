#!/usr/bin/env python3
"""Generate image captions through an OpenAI-compatible hosted vLLM server."""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import logging
import mimetypes
import os
import re
from datetime import datetime
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import AsyncOpenAI
from tqdm import tqdm

load_dotenv()

LOGGER = logging.getLogger(__name__)
SCRIPT_DIR = Path(__file__).resolve().parent


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate captions for downloaded images with a hosted vLLM OpenAI API."
    )
    parser.add_argument("--out", type=Path, default=Path(os.getenv("RECAPTION_OUT", "./recaption-data")))
    parser.add_argument("--input", type=Path, default=None,
                        help="Filtered parquet; defaults to <out>/source/downloaded_images.parquet.")
    parser.add_argument("--output", type=Path, default=None,
                        help="Caption JSONL; defaults to <out>/captions/hosted_vllm.jsonl.")
    parser.add_argument("--system-instruction", type=Path,
                        default=SCRIPT_DIR / "prompts" / "system_instruction_template.md")
    parser.add_argument("--user-instruction", type=Path,
                        default=SCRIPT_DIR / "prompts" / "user_instruction_template.md")
    parser.add_argument("--model-name", "--model", dest="model_name",
                        default=os.getenv("VLLM_MODEL", "google/gemma-3-27b-it"))
    parser.add_argument("--api-base", default=os.getenv("API_BASE"), help="OpenAI-compatible base URL for the vLLM hosted model.")
    parser.add_argument(
        "--api-bases",
        default=os.getenv("API_BASES"),
        help="Comma-separated OpenAI-compatible base URLs; rows are distributed round-robin.",
    )
    parser.add_argument("--api-key", default=os.getenv("API_KEY", "EMPTY"))
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--timeout", type=float, default=3000.0,
                        help="Timeout in seconds for each API request.")
    parser.add_argument("--max-retries", type=int, default=5,
                        help="Number of retries per sample after the initial request.")
    parser.add_argument("--max-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=-1,
                        help="vLLM sampling limit; -1 disables top-k filtering.")
    parser.add_argument("--enable-thinking", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Generate captions for only the first 100 images.",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--rerun",
        action="store_true",
        help="Retry only rows whose latest output record failed.",
    )
    mode_group.add_argument(
        "--resume",
        action="store_true",
        help="Process rows without an existing successful caption.",
    )
    return parser.parse_args()


def _load_output_statuses(output_path: Path) -> tuple[set[str], set[str]]:
    if not output_path.exists():
        return set(), set()
    completed = set()
    failed = set()
    with output_path.open() as output_file:
        for line in output_file:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                LOGGER.warning("Ignoring malformed output line in %s", output_path)
                continue
            if row.get("key") is None:
                continue
            key = str(row["key"])
            if (
                row.get("status") == "DONE"
                and row.get("new_caption")
                and "new_reasoning" in row
            ):
                completed.add(key)
                failed.discard(key)
            elif row.get("status") == "FAILED":
                failed.add(key)
                completed.discard(key)
    return completed, failed


def _image_data_url(image_path: Path) -> str:
    media_type = mimetypes.guess_type(image_path.name)[0] or "image/jpeg"
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{media_type};base64,{encoded}"


def _load_instructions(system_path: Path, user_path: Path) -> tuple[str, str]:
    system_instruction = system_path.read_text().strip()
    user_instruction = user_path.read_text().strip()
    if "{image}" not in user_instruction:
        raise ValueError(f"User instruction template must contain {{image}}: {user_path}")
    user_text = user_instruction.replace("{image}", "", 1).strip()
    return system_instruction, user_text


def _configure_logging(out_dir: Path, model_name: str) -> Path:
    log_dir = out_dir / "logs" / "caption_generation"
    log_dir.mkdir(parents=True, exist_ok=True)
    safe_model_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", model_name).strip("._") or "model"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"{safe_model_name}_{timestamp}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(log_path), logging.StreamHandler()],
    )
    return log_path


def _api_bases(args: argparse.Namespace) -> list[str]:
    configured = args.api_bases or args.api_base
    bases = [base.strip() for base in (configured or "").split(",") if base.strip()]
    if not bases:
        raise ValueError("At least one API base URL is required via API_BASE or API_BASES")
    return bases


async def _generate_one(
    client: AsyncOpenAI,
    row: object,
    images_root: Path,
    model_name: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    enable_thinking: bool,
    seed: int,
    timeout: float,
    max_retries: int,
    system_instruction: str,
    user_instruction: str,
) -> dict:
    key = str(row.key)
    image_path = images_root.parent / str(row.image_path)
    image_url = _image_data_url(image_path)
    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            response = await client.chat.completions.create(
                model=model_name,
                messages=[
                    {
                        "role": "system",
                        "content": system_instruction,
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": image_url}},
                            {"type": "text", "text": user_instruction},
                        ],
                    },
                ],
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                extra_body={
                    "top_k": top_k,
                    "chat_template_kwargs": {"enable_thinking": enable_thinking},
                },
                timeout=timeout,
            )
            message = response.choices[0].message
            reasoning = (
                getattr(message, "reasoning_content", None)
                or getattr(message, "reasoning", None)
                or ""
            )
            return {
                "key": key,
                "url": getattr(row, "url", None),
                "image_path": str(row.image_path),
                "original_caption": getattr(row, "caption", None),
                "new_caption": message.content.strip() if message.content else "",
                "new_reasoning": reasoning.strip() if reasoning else "",
                "model": model_name,
                "status": "DONE",
                "comments": "",
                "generation_params": {
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "top_p": top_p,
                    "top_k": top_k,
                    "enable_thinking": enable_thinking,
                    "seed": seed,
                },
            }
        except Exception as error:  # API clients expose several retryable exception types.
            last_error = error
            if attempt < max_retries:
                await asyncio.sleep(2 ** attempt)
    raise RuntimeError(f"caption failed for key={key}: {last_error}") from last_error


async def _run(args: argparse.Namespace) -> None:
    input_path = args.input or args.out / "source" / "downloaded_images.parquet"
    model_output_name = args.model_name.replace("/", "--")
    default_output_name = (
        f"smoke_test_{model_output_name}_generated_captions.jsonl"
        if args.smoke_test
        else f"{model_output_name}_generated_captions.jsonl"
    )
    output_path = args.output or args.out / "captions" / default_output_name
    output_path.parent.mkdir(parents=True, exist_ok=True)
    images_root = args.out / "images"
    system_instruction, user_instruction = _load_instructions(
        args.system_instruction, args.user_instruction
    )

    source = pd.read_parquet(input_path)
    required = {"key", "image_path"}
    missing = required - set(source.columns)
    if missing:
        raise ValueError(f"{input_path} is missing required columns: {sorted(missing)}")
    if args.smoke_test:
        source = source.head(100)
    elif args.max_images is not None:
        source = source.head(args.max_images)

    completed, failed = _load_output_statuses(output_path)
    rows = list(source.itertuples(index=False))
    skipped_completed_keys = [row.key for row in rows if str(row.key) in completed]
    for key in skipped_completed_keys:
        LOGGER.info("Skipping already completed caption key=%s", key)
    if args.rerun:
        pending = [row for row in rows if str(row.key) in failed]
        skipped = len(rows) - len(pending)
        LOGGER.info("Rerunning %d failed captions; skipping %d other rows", len(pending), skipped)
    elif args.resume:
        skipped = sum(str(row.key) in completed for row in rows)
        pending = [row for row in rows if str(row.key) not in completed]
        LOGGER.info("Resuming %d remaining rows; skipping %d successful captions", len(pending), skipped)
    else:
        skipped = 0
        pending = rows
    LOGGER.info("Loaded %d rows; %d skipped; %d pending", len(rows), skipped, len(pending))
    api_bases = _api_bases(args)
    clients = [AsyncOpenAI(api_key=args.api_key, base_url=api_base) for api_base in api_bases]
    LOGGER.info("Using %d API base(s): %s", len(api_bases), ", ".join(api_bases))
    semaphore = asyncio.Semaphore(args.concurrency)
    output_lock = asyncio.Lock()
    progress = tqdm(total=len(pending), desc="Generating captions", unit="image")
    succeeded = 0
    failed = 0

    async def process(row: object, client: AsyncOpenAI) -> None:
        nonlocal succeeded, failed
        try:
            async with semaphore:
                result = await _generate_one(
                    client, row, images_root, args.model_name, args.max_tokens, args.temperature,
                    args.top_p, args.top_k, args.enable_thinking, args.seed,
                    args.timeout, args.max_retries, system_instruction, user_instruction,
                )
            succeeded += 1
            async with output_lock:
                with output_path.open("a") as output_file:
                    output_file.write(json.dumps(result, ensure_ascii=False) + "\n")
                    output_file.flush()
        except Exception as error:
            LOGGER.error("%s", error)
            failed_result = {
                "key": str(row.key),
                "url": getattr(row, "url", None),
                "image_path": str(row.image_path),
                "original_caption": getattr(row, "caption", None),
                "new_caption": "",
                "new_reasoning": "",
                "model": args.model_name,
                "status": "FAILED",
                "comments": str(error),
                "generation_params": {
                    "max_tokens": args.max_tokens,
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "top_k": args.top_k,
                    "enable_thinking": args.enable_thinking,
                    "seed": args.seed,
                },
            }
            async with output_lock:
                with output_path.open("a") as output_file:
                    output_file.write(json.dumps(failed_result, ensure_ascii=False) + "\n")
                    output_file.flush()
            failed += 1
        finally:
            progress.update(1)
            progress.set_postfix(succeeded=succeeded, failed=failed)
            LOGGER.info(
                "Caption progress: succeeded=%d failed=%d processed=%d/%d",
                succeeded,
                failed,
                succeeded + failed,
                len(pending),
            )

    batch_size = max(args.concurrency * 4, 1)
    for start in range(0, len(pending), batch_size):
        await asyncio.gather(
            *(process(row, clients[index % len(clients)])
              for index, row in enumerate(pending[start:start + batch_size], start=start))
        )
    progress.close()
    await asyncio.gather(*(client.close() for client in clients))
    LOGGER.info("Caption output written to %s", output_path)


def main() -> None:
    args = _parse_args()
    received_args = vars(args).copy()
    if received_args.get("api_key"):
        received_args["api_key"] = "<redacted>"
    print(f"Received CLI arguments: {received_args}", flush=True)

    args.out = Path(os.getenv("RECAPTION_OUT", "./recaption-data"))
    log_path = _configure_logging(args.out, args.model_name)
    LOGGER.info("Caption generation log: %s", log_path)
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()