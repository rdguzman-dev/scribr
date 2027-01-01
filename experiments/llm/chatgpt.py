"""Prepare and collect ChatGPT-interface transcription transcripts.

The ChatGPT web interface is an external baseline, so the harness cannot
record its requests directly. `prepare` writes exact per-example prompts,
shown-input hashes, and empty response files. `collect` combines those files
into a schema-version-1 transcript for offline `external.py` scoring.
"""

import argparse
from pathlib import Path
from typing import Any

from experiments.common.json import read_json, write_json
from experiments.common.materialize import Manifest
from experiments.common.transcription import load_recordings
from experiments.llm.external import PROTOCOLS, SCHEMA_VERSION, load_transcript
from scribr.llm.prompts import DEFAULT_PROMPT_VERSION, transcription_prompt

PREPARED_SCHEMA_VERSION = 1
DEFAULT_PROTOCOL = "chatgpt"
DEFAULT_MODEL = "gpt-6.3-astra"


def _default_environment(model: str) -> dict[str, Any]:
    return {
        "product": "ChatGPT",
        "interface": "web",
        "model": model,
        "tools_allowed": True,
    }


def _default_parameters() -> dict[str, Any]:
    return {
        "quantize": True,
        "input_representation": "audio",
        "time_origin_beats": 0.0,
        "generation_options": {},
    }


def prepare_chatgpt_run(
    manifest: Manifest,
    manifest_dir: Path,
    output_dir: Path,
    *,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    protocol: str = DEFAULT_PROTOCOL,
    model: str = DEFAULT_MODEL,
    force: bool = False,
) -> Path:
    """Write exact prompts, response files, and a transcript template.

    The model never receives references; only the committed WAV paths and
    manifest hashes enter the prompt packet. Existing response files are kept
    when `force` rewrites the packet.

    Args:
        manifest: Materialized examples to run in manifest order.
        manifest_dir: Root holding the manifest WAV files.
        output_dir: Destination for `prepared.json`, `prompt_packet.md`, and
            `responses/`.
        prompt_version: Versioned prompt template to render per example.
        protocol: External protocol label (`chatgpt` or `tool_assisted`).
        model: Model label recorded in the transcript.
        force: Overwrite an existing `prepared.json` and packet.

    Returns:
        Path to the written `prepared.json` file.
    """
    if protocol not in PROTOCOLS:
        raise ValueError("protocol must be chatgpt or tool_assisted")

    output_dir = Path(output_dir)
    prepared_path = output_dir / "prepared.json"
    if prepared_path.exists() and not force:
        raise FileExistsError(
            f"{prepared_path} already exists; pass --force to overwrite"
        )

    manifest_dir = Path(manifest_dir)
    tempo = manifest.config.synthesis.tempo
    recordings = {
        recording.example_id: recording
        for recording in load_recordings(manifest, manifest_dir)
    }
    examples = []
    response_files: list[str] = []
    packet_lines = [
        "# ChatGPT interface transcription packet",
        "",
        f"- Model: `{model}`",
        f"- Prompt version: `{prompt_version}`",
        f"- Protocol: `{protocol}`",
        "",
        "For each example, start a fresh conversation, upload only the listed",
        "WAV file, paste the exact prompt, and save the raw response text in the",
        "listed response file. Never show reference note tables. If a response",
        "uses a tool, edit `prepared.json` before collecting to set the protocol",
        "and `tool_use` fields for that example.",
        "",
    ]
    for position, example in enumerate(manifest.examples, start=1):
        recording = recordings[example.id]
        duration_beats = recording.audio.size / recording.sample_rate * tempo / 60.0
        prompt = transcription_prompt(
            tempo,
            duration_beats,
            version=prompt_version,
            provider="openai",
        )
        wav_name = Path(example.wav).name
        response_file = f"responses/{example.id}.txt"
        entry = {
            "id": example.id,
            "wav": example.wav,
            "wav_name": wav_name,
            "wav_sha256": example.wav_sha256,
            "prompt": prompt,
            "shown_inputs": [{"name": wav_name, "sha256": example.wav_sha256}],
            "model_environment": {
                "model": model,
                "product": "ChatGPT",
                "interface": "web",
            },
            "conversation_state": "fresh conversation",
            "tool_use": [],
            "response_file": response_file,
        }
        examples.append(entry)
        response_files.append(response_file)
        packet_lines.extend(
            [
                f"## {position}. `{example.id}`",
                "",
                (
                    f"- Upload: `{manifest_dir / example.wav}` "
                    f"(shown name `{wav_name}`, SHA-256 "
                    f"`{example.wav_sha256}`)"
                ),
                f"- Save raw response to: `{response_file}`",
                "",
                "```text",
                prompt,
                "```",
                "",
            ]
        )

    prepared = {
        "schema_version": PREPARED_SCHEMA_VERSION,
        "protocol": protocol,
        "model": model,
        "prompt_version": prompt_version,
        "environment": _default_environment(model),
        "parameters": _default_parameters(),
        "input_representation": "audio",
        "examples": examples,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for response_file in response_files:
        response_path = output_dir / response_file
        response_path.parent.mkdir(parents=True, exist_ok=True)
        response_path.touch(exist_ok=True)
    write_json(prepared, prepared_path)
    (output_dir / "prompt_packet.md").write_text(
        "\n".join(packet_lines), encoding="utf-8"
    )
    return prepared_path


def collect_transcript(
    prepared_path: Path,
    output_path: Path,
    *,
    responses_dir: Path | None = None,
) -> Path:
    """Combine recorded responses into an external transcript JSON file.

    Args:
        prepared_path: Path to the `prepared.json` written by
            `prepare_chatgpt_run`.
        output_path: Destination for the schema-version-1 transcript.
        responses_dir: Directory holding `<id>.txt` responses, defaulting to
            `responses/` next to `prepared.json`.

    Returns:
        Path to the written transcript.
    """
    prepared_path = Path(prepared_path)
    output_path = Path(output_path)
    data = read_json(prepared_path)
    if (
        not isinstance(data, dict)
        or data.get("schema_version") != PREPARED_SCHEMA_VERSION
    ):
        raise ValueError("unsupported prepared chatgpt schema_version")
    responses_dir = (
        Path(responses_dir)
        if responses_dir is not None
        else prepared_path.parent / "responses"
    )

    missing: list[str] = []
    empty: list[str] = []
    examples = []
    for entry in data["examples"]:
        response_path = responses_dir / f"{entry['id']}.txt"
        if not response_path.is_file():
            missing.append(entry["id"])
            continue
        raw_response = response_path.read_text(encoding="utf-8")
        if not raw_response.strip():
            empty.append(entry["id"])
        examples.append(
            {
                "id": entry["id"],
                "prompt": entry["prompt"],
                "shown_inputs": entry["shown_inputs"],
                "model_environment": entry["model_environment"],
                "conversation_state": entry["conversation_state"],
                "tool_use": entry["tool_use"],
                "raw_response": raw_response,
            }
        )
    if missing:
        raise ValueError(f"missing response files for: {', '.join(missing)}")
    if empty:
        raise ValueError(f"empty response files for: {', '.join(empty)}")

    transcript = {
        "schema_version": SCHEMA_VERSION,
        "protocol": data["protocol"],
        "model": data["model"],
        "prompt_version": data["prompt_version"],
        "environment": data["environment"],
        "parameters": data["parameters"],
        "input_representation": data.get(
            "input_representation",
            data["parameters"].get("input_representation", "audio"),
        ),
        "examples": examples,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(transcript, output_path)
    load_transcript(output_path)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser(
        "prepare", help="write prompts and response files for a run"
    )
    prepare.add_argument("--manifest", type=Path, required=True)
    prepare.add_argument("--output-dir", type=Path, required=True)
    prepare.add_argument("--prompt-version", default=DEFAULT_PROMPT_VERSION)
    prepare.add_argument("--protocol", choices=PROTOCOLS, default=DEFAULT_PROTOCOL)
    prepare.add_argument("--model", default=DEFAULT_MODEL)
    prepare.add_argument("--force", action="store_true")

    collect = subparsers.add_parser(
        "collect", help="build a transcript from recorded responses"
    )
    collect.add_argument("--prepared", type=Path, required=True)
    collect.add_argument("--output", type=Path, required=True)
    collect.add_argument("--responses-dir", type=Path)

    args = parser.parse_args()
    if args.command == "prepare":
        try:
            manifest = Manifest.load(args.manifest)
            path = prepare_chatgpt_run(
                manifest,
                args.manifest.parent,
                args.output_dir,
                prompt_version=args.prompt_version,
                protocol=args.protocol,
                model=args.model,
                force=args.force,
            )
        except (OSError, ValueError, KeyError, TypeError) as error:
            parser.error(str(error))
        print(f"Wrote {path}")
        print(f"Wrote {path.parent / 'prompt_packet.md'}")
        return

    try:
        path = collect_transcript(
            args.prepared,
            args.output,
            responses_dir=args.responses_dir,
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
