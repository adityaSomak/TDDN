#!/usr/bin/env python3
"""Generate image captions through an OpenAI-compatible hosted vLLM server."""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import mimetypes
import time
from datetime import datetime
from pathlib import Path
from typing import TextIO

import hydra
import pandas as pd
from dotenv import load_dotenv
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf
from openai import AsyncOpenAI
from tqdm import tqdm

LOGGER = logging.getLogger(__name__)
SCRIPT_DIR = Path(__file__).resolve().parent
load_dotenv(SCRIPT_DIR / ".env")


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Expected a boolean value, got {value!r}")


def _load_output_statuses(
    output_path: Path,
    key_field: str,
    status_field: str,
    new_caption_field: str,
    new_reasoning_field: str,
) -> tuple[set[str], set[str]]:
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
            if row.get(key_field) is None:
                continue
            key = str(row[key_field])
            if (
                row.get(status_field) == "DONE"
                and row.get(new_caption_field)
                and new_reasoning_field in row
            ):
                completed.add(key)
                failed.discard(key)
            elif row.get(status_field) == "FAILED":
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


def _configure_logging(out_dir: Path) -> Path:
    log_dir = out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    log_path = log_dir / f"caption_generation_{timestamp}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(log_path), logging.StreamHandler()],
        force=True,
    )
    # Avoid one INFO line per API request from the OpenAI/httpx stack. At dataset
    # scale that log traffic is substantial and duplicates our progress reporting.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)
    return log_path


def _api_bases(cfg: DictConfig) -> list[str]:
    configured = cfg.api.bases or cfg.api.base
    bases = [base.strip() for base in (configured or "").split(",") if base.strip()]
    if not bases:
        raise ValueError("At least one API base URL is required via API_BASE or API_BASES")
    return bases


async def _generate_one(
    client: AsyncOpenAI,
    row: tuple[object, object, object, object],
    images_root: Path,
    fields: DictConfig,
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
    key, url, relative_image_path, caption = row
    key = str(key)
    image_path = images_root.parent / str(relative_image_path)
    LOGGER.info("Sample started: key=%s image=%s", key, relative_image_path)
    # Reading and base64 encoding large images synchronously stalls every request in
    # the event loop. Keep it outside the loop so completed inference requests can
    # be handled while the next images are prepared.
    image_url = await asyncio.to_thread(_image_data_url, image_path)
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
                fields.key: key,
                fields.url: url,
                fields.image_path: str(relative_image_path),
                fields.caption: caption,
                fields.new_caption: message.content.strip() if message.content else "",
                fields.new_reasoning: reasoning.strip() if reasoning else "",
                fields.model: model_name,
                fields.status: "DONE",
                fields.comments: "",
                fields.generation_params: {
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
                retry_delay = 2 ** attempt
                LOGGER.warning(
                    "Sample request failed; retrying: key=%s attempt=%d/%d delay=%ds error=%s",
                    key,
                    attempt + 1,
                    max_retries + 1,
                    retry_delay,
                    error,
                )
                await asyncio.sleep(retry_delay)
    raise RuntimeError(f"caption failed for key={key}: {last_error}") from last_error


async def _run(cfg: DictConfig) -> None:
    out_dir = Path(to_absolute_path(str(cfg.paths.out)))
    smoke_test = _as_bool(cfg.run.smoke_test)
    rerun = _as_bool(cfg.run.rerun)
    resume = _as_bool(cfg.run.resume)
    enable_thinking = _as_bool(cfg.generation.enable_thinking)
    input_path = (
        Path(to_absolute_path(str(cfg.paths.input)))
        if cfg.paths.input
        else out_dir / "source" / "downloaded_images.parquet"
    )
    model_name = str(cfg.model.name)
    model_output_name = model_name.replace("/", "--")
    default_output_name = (
        f"smoke_test_{model_output_name}_generated-captions.jsonl"
        if smoke_test
        else f"{model_output_name}_generated-captions.jsonl"
    )
    output_path = (
        Path(to_absolute_path(str(cfg.paths.output)))
        if cfg.paths.output
        else out_dir / "captions" / default_output_name
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    images_root = out_dir / "images"
    system_instruction_path = (
        Path(to_absolute_path(str(cfg.paths.system_instruction)))
        if cfg.paths.system_instruction
        else SCRIPT_DIR / "prompts" / "system_instruction_template.md"
    )
    user_instruction_path = (
        Path(to_absolute_path(str(cfg.paths.user_instruction)))
        if cfg.paths.user_instruction
        else SCRIPT_DIR / "prompts" / "user_instruction_template.md"
    )
    system_instruction, user_instruction = _load_instructions(
        system_instruction_path, user_instruction_path
    )

    fields = cfg.fields
    output_fields = [
        fields.key,
        fields.url,
        fields.image_path,
        fields.caption,
        fields.new_caption,
        fields.new_reasoning,
        fields.model,
        fields.status,
        fields.comments,
        fields.response_time,
        fields.generation_params,
    ]
    duplicate_fields = sorted(
        field for field in set(output_fields) if output_fields.count(field) > 1
    )
    if duplicate_fields:
        raise ValueError(f"Output field names must be unique; duplicates: {duplicate_fields}")
    source = pd.read_parquet(input_path)
    input_fields = [fields.key, fields.url, fields.image_path, fields.caption]
    required = set(input_fields)
    missing = required - set(source.columns)
    if missing:
        raise ValueError(f"{input_path} is missing required columns: {sorted(missing)}")
    if smoke_test:
        source = source.head(100)
    elif cfg.run.max_images is not None:
        source = source.head(int(cfg.run.max_images))

    completed, failed = _load_output_statuses(
        output_path,
        fields.key,
        fields.status,
        fields.new_caption,
        fields.new_reasoning,
    )
    rows = list(source[input_fields].itertuples(index=False, name=None))
    if rerun:
        pending = [row for row in rows if str(row[0]) in failed]
        skipped = len(rows) - len(pending)
        LOGGER.info("Rerunning %d failed captions; skipping %d other rows", len(pending), skipped)
    elif resume:
        skipped = sum(str(row[0]) in completed for row in rows)
        pending = [row for row in rows if str(row[0]) not in completed]
        LOGGER.info("Resuming %d remaining rows; skipping %d successful captions", len(pending), skipped)
    else:
        skipped = 0
        pending = rows
    LOGGER.info("Loaded %d rows; %d skipped; %d pending", len(rows), skipped, len(pending))
    api_bases = _api_bases(cfg)
    clients = [AsyncOpenAI(api_key=cfg.api.key, base_url=api_base) for api_base in api_bases]
    LOGGER.info("Using %d API base(s): %s", len(api_bases), ", ".join(api_bases))
    if cfg.generation.concurrency is not None:
        total_concurrency = int(cfg.generation.concurrency)
        if total_concurrency < 1:
            raise ValueError("generation.concurrency must be at least 1")
        quotient, remainder = divmod(total_concurrency, len(clients))
        worker_counts = [quotient + (index < remainder) for index in range(len(clients))]
    elif cfg.generation.concurrency_per_instance is not None:
        concurrency_per_instance = int(cfg.generation.concurrency_per_instance)
        if concurrency_per_instance < 1:
            raise ValueError("generation.concurrency_per_instance must be at least 1")
        worker_counts = [concurrency_per_instance] * len(clients)
    else:
        worker_counts = [32] * len(clients)
    LOGGER.info(
        "Starting %d request workers across instances: %s",
        sum(worker_counts),
        ", ".join(str(count) for count in worker_counts),
    )

    progress = tqdm(
        total=len(pending), desc="Generating captions", unit="image", mininterval=1.0
    )
    succeeded = 0
    failed = 0
    queue: asyncio.Queue[tuple[object, object, object, object]] = asyncio.Queue()
    for row in pending:
        queue.put_nowait(row)

    async def process(
        row: tuple[object, object, object, object],
        client: AsyncOpenAI,
        output_file: TextIO,
    ) -> None:
        nonlocal succeeded, failed
        key = str(row[0])
        started_at = time.perf_counter()
        try:
            result = await _generate_one(
                client, row, images_root, fields, model_name,
                int(cfg.generation.max_tokens), float(cfg.generation.temperature),
                float(cfg.generation.top_p), int(cfg.generation.top_k),
                enable_thinking, int(cfg.generation.seed),
                float(cfg.generation.timeout), int(cfg.generation.max_retries),
                system_instruction, user_instruction,
            )
            response_time = time.perf_counter() - started_at
            result[fields.response_time] = round(response_time, 6)
            succeeded += 1
            output_file.write(json.dumps(result, ensure_ascii=False) + "\n")
            output_file.flush()
            LOGGER.info(
                "Sample completed: key=%s status=DONE response_time_seconds=%.6f",
                key,
                response_time,
            )
        except Exception as error:
            response_time = time.perf_counter() - started_at
            LOGGER.exception(
                "Sample completed: key=%s status=FAILED response_time_seconds=%.6f error=%s",
                key,
                response_time,
                error,
            )
            key, url, relative_image_path, caption = row
            failed_result = {
                fields.key: str(key),
                fields.url: url,
                fields.image_path: str(relative_image_path),
                fields.caption: caption,
                fields.new_caption: "",
                fields.new_reasoning: "",
                fields.model: model_name,
                fields.status: "FAILED",
                fields.comments: str(error),
                fields.response_time: round(response_time, 6),
                fields.generation_params: {
                    "max_tokens": int(cfg.generation.max_tokens),
                    "temperature": float(cfg.generation.temperature),
                    "top_p": float(cfg.generation.top_p),
                    "top_k": int(cfg.generation.top_k),
                    "enable_thinking": enable_thinking,
                    "seed": int(cfg.generation.seed),
                },
            }
            output_file.write(json.dumps(failed_result, ensure_ascii=False) + "\n")
            output_file.flush()
            failed += 1
        finally:
            progress.update(1)
            progress.set_postfix(succeeded=succeeded, failed=failed, refresh=False)
            processed = succeeded + failed
            if processed % 100 == 0 or processed == len(pending):
                LOGGER.info(
                    "Caption progress: succeeded=%d failed=%d processed=%d/%d",
                    succeeded,
                    failed,
                    processed,
                    len(pending),
                )

    async def worker(client: AsyncOpenAI, output_file: TextIO) -> None:
        while True:
            try:
                row = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            try:
                await process(row, client, output_file)
            finally:
                queue.task_done()

    try:
        # The handle remains open for the run. Writes contain no await and therefore
        # cannot interleave between cooperative asyncio workers.
        with output_path.open("a") as output_file:
            await asyncio.gather(
                *(
                    worker(client, output_file)
                    for client, worker_count in zip(clients, worker_counts)
                    for _ in range(worker_count)
                )
            )
    finally:
        progress.close()
        await asyncio.gather(*(client.close() for client in clients))
    LOGGER.info("Caption output written to %s", output_path)


@hydra.main(version_base=None, config_path=".", config_name="generate_captions")
def main(cfg: DictConfig) -> None:
    out_dir = Path(to_absolute_path(str(cfg.paths.out)))
    log_path = _configure_logging(out_dir)
    LOGGER.info("Caption generation log: %s", log_path)

    printable_config = OmegaConf.to_container(cfg, resolve=True)
    printable_config["api"]["key"] = "<redacted>"
    LOGGER.info("Configuration:\n%s", OmegaConf.to_yaml(printable_config))

    try:
        asyncio.run(_run(cfg))
    except Exception:
        LOGGER.exception("Caption generation failed")
        raise
    LOGGER.info("Caption generation finished successfully")


if __name__ == "__main__":
    main()
