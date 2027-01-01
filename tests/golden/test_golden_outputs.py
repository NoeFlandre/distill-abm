"""Compare complete artifact trees with reviewed snapshots, so refactors cannot silently change outputs.

Paths, run IDs, timestamps, and durations are masked. Images are only recorded as present, because their bytes
depend on the plotting stack. To keep the snapshots reviewable, long files are pinned by their first lines and a
digest, and repeated files point at their first copy. Regenerate after an intended change with
``UPDATE_GOLDEN=1 uv run pytest tests/golden``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from pathlib import Path

import pytest

from distill_abm.configs.loader import load_prompts_config
from distill_abm.configs.models import PromptsConfig
from distill_abm.eval.metrics import SummaryScores
from distill_abm.ingest.ingest_smoke import run_ingest_smoke_suite
from distill_abm.llm.adapters.base import LLMAdapter, LLMRequest, LLMResponse
from distill_abm.pipeline import run as run_module
from distill_abm.pipeline.doe_smoke import (
    DoESmokeAbmInput,
    DoESmokeModelSpec,
    DoESmokePlotInput,
    DoESmokePromptVariant,
    run_doe_smoke_suite,
)
from distill_abm.pipeline.full_case_matrix_smoke import FullCaseMatrixCaseSpec, run_full_case_matrix_smoke
from distill_abm.pipeline.full_case_smoke import FullCasePlotInput, FullCaseSmokeInput, run_full_case_smoke
from distill_abm.pipeline.quantitative_smoke import run_quantitative_smoke, run_quantitative_smoke_multi_llm
from distill_abm.pipeline.run_state import build_run_signature

SNAPSHOTS = Path(__file__).parent / "snapshots"
REPO_ROOT = Path(__file__).parents[2]
MODEL = "nvidia/nemotron-nano-12b-v2-vl:free"
MAX_INLINE_CHARACTERS = 5000
_MASKS = (
    (re.compile(r"run_\d{8}_\d{6}_\d{6}"), "<RUN>"),
    (re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(\+00:00|Z)?"), "<TIME>"),
    (re.compile(r'("run_signature": )"[0-9a-f]{64}"'), r'\1"<PATH-DEPENDENT>"'),
    (re.compile(r'("[a-z_]*(?:duration|elapsed|latency)[a-z_]*": )[\d.e-]+'), r"\1<DURATION>"),
)


def _mask(text: str, tmp_path: Path) -> str:
    text = text.replace(str(tmp_path), "<TMP>").replace(str(REPO_ROOT), "<REPO>")
    for pattern, replacement in _MASKS:
        text = pattern.sub(replacement, text)
    return text


def _snapshot_tree(root: Path, tmp_path: Path) -> dict[str, list[str]]:
    tree: dict[str, list[str]] = {}
    first_copy: dict[str, str] = {}
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        name = _mask(path.relative_to(root).as_posix(), tmp_path)
        if path.suffix == ".png":
            tree[name] = ["<image>"]
            continue
        text = _mask(path.read_bytes().decode("utf-8"), tmp_path)
        if text and text in first_copy:
            tree[name] = [f"<same as {first_copy[text]}>"]
            continue
        first_copy[text] = name
        lines = text.splitlines(keepends=True)
        if len(text) > MAX_INLINE_CHARACTERS or "records" in path.parts:
            lines = [*lines[:2], f"<sha256 {hashlib.sha256(text.encode('utf-8')).hexdigest()}>"]
        tree[name] = lines
    return tree


def _assert_matches_snapshot(name: str, root: Path, tmp_path: Path) -> None:
    actual = _snapshot_tree(root, tmp_path)
    snapshot = SNAPSHOTS / f"{name}.json"
    if os.environ.get("UPDATE_GOLDEN"):
        snapshot.write_text(json.dumps(actual, indent=0, ensure_ascii=False) + "\n", encoding="utf-8")
    expected = json.loads(snapshot.read_text(encoding="utf-8"))
    assert sorted(actual) == sorted(expected)
    for path, lines in expected.items():
        assert actual[path] == lines, path


class _EchoingAdapter(LLMAdapter):
    """Answer from the prompt alone, so call order cannot change any artifact."""

    provider = "openrouter"

    def __init__(self, *, structured: bool = False) -> None:
        self._structured = structured

    def complete(self, request: LLMRequest) -> LLMResponse:
        prompt = "\n".join(message.content for message in request.messages)
        answer = f"The simulated metric rises steadily ({len(prompt)} prompt characters)."
        text = json.dumps({"response_text": answer}) if self._structured else answer
        return LLMResponse(
            provider=self.provider,
            model=request.model,
            text=text,
            raw={
                "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
                "choices": [{"message": {"content": text}}],
            },
        )


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _write_simulation(tmp_path: Path) -> tuple[Path, Path, Path]:
    # Curved on purpose: on a straight line, inflection detection reads rounding noise that varies by CPU.
    rows = [f"{tick};{tick**2 * (19.5 - tick) / 40 + 1};{20 - tick**2 * (19.5 - tick) / 50}" for tick in range(12)]
    csv_path = _write(tmp_path / "simulation.csv", "\n".join(["[step];metric-a;metric-b", *rows]) + "\n")
    parameters_path = _write(tmp_path / "parameters.txt", "number-of-agents: 1000\n")
    documentation_path = _write(tmp_path / "documentation.txt", "Model documentation.\n")
    return csv_path, parameters_path, documentation_path


def _write_summarizer_run(tmp_path: Path, *, label: str, model: str) -> Path:
    """Write the matrix and summarizer artifacts that quantitative scoring reads."""
    matrix_root = tmp_path / label / "matrix" / "runs" / "run_1"
    summarizer_root = tmp_path / label / "summaries" / "runs" / "run_1"
    design = (
        ("none", "plot"),
        ("role", "table"),
        ("insights", "plot+table"),
        ("example", "plot"),
        ("role+insights", "plot+table"),
        ("all_three", "table"),
    )
    cases: list[dict[str, object]] = []
    review: list[dict[str, str]] = []
    for index, (prompt_variant, evidence_mode) in enumerate(design, start=1):
        case_id = f"{index:02d}_grazing_{prompt_variant}_{evidence_mode.replace('+', '_plus_')}_rep1"
        case_dir = matrix_root / "cases" / case_id
        metadata: dict[str, object] = {
            "case_id": case_id,
            "abm": "grazing",
            "evidence_mode": evidence_mode,
            "prompt_variant": prompt_variant,
            "repetition": 1,
            "model": model,
        }
        context = _write(case_dir / "02_context" / "context_output.txt", f"context {case_id}")
        _write(case_dir / "00_case_summary.json", json.dumps(metadata))
        cases.append({**metadata, "case_dir": str(case_dir), "success": True})
        for mode in ("none", "bart", "bert", "t5"):
            summary = _write(
                summarizer_root / "bundles" / case_id / "02_summaries" / f"{mode}.txt",
                f"{label} summary {mode} {prompt_variant} {evidence_mode}",
            )
            review.append(
                {
                    "bundle_id": case_id,
                    "case_id": case_id,
                    "abm": "grazing",
                    "mode": mode,
                    "success": "True",
                    "context_output_path": str(context),
                    "summary_output_path": str(summary),
                }
            )
    _write(matrix_root / "smoke_full_case_matrix_report.json", json.dumps({"cases": cases}))
    with (summarizer_root / "review.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(review[0]))
        writer.writeheader()
        writer.writerows(review)
    return summarizer_root


def _score_from_text(reference: str, candidate: str) -> SummaryScores:
    """Spread scores deterministically over both texts so every factor has an effect."""
    digest = hashlib.sha256(f"{len(reference)}|{candidate}".encode()).digest()
    values = [round(byte / 255, 6) for byte in digest[:9]]
    return SummaryScores(
        token_f1=values[0],
        precision=values[1],
        recall=values[2],
        bleu=values[3],
        meteor=values[4],
        rouge1=values[5],
        rouge2=values[6],
        rouge_l=values[7],
        flesch_reading_ease=values[8] * 100,
        reference_length=1,
        candidate_length=1,
    )


def test_quantitative_single_llm_outputs(tmp_path: Path) -> None:
    source_root = _write_summarizer_run(tmp_path, label="first", model=MODEL)
    result = run_quantitative_smoke(
        source_root=source_root, output_root=tmp_path / "out", score_summary_fn=_score_from_text
    )
    assert len(result.reference_roots) > 1
    _assert_matches_snapshot("quantitative_single_llm", tmp_path / "out", tmp_path)


def test_quantitative_multi_llm_outputs(tmp_path: Path) -> None:
    source_roots = (
        _write_summarizer_run(tmp_path, label="first", model=MODEL),
        _write_summarizer_run(tmp_path, label="second", model="qwen/qwen3.5-27b"),
    )
    run_quantitative_smoke_multi_llm(
        source_roots=source_roots, output_root=tmp_path / "out", score_summary_fn=_score_from_text
    )
    _assert_matches_snapshot("quantitative_multi_llm", tmp_path / "out", tmp_path)


def test_doe_smoke_outputs(tmp_path: Path) -> None:
    csv_path, parameters_path, documentation_path = _write_simulation(tmp_path)
    plot_path = tmp_path / "1.png"
    plot_path.write_bytes(b"png")
    run_doe_smoke_suite(
        abm_inputs={
            "grazing": DoESmokeAbmInput(
                abm="grazing",
                csv_path=csv_path,
                parameters_path=parameters_path,
                documentation_path=documentation_path,
                metric_pattern="metric-a",
                metric_description="herd size",
                plots=[
                    DoESmokePlotInput(
                        plot_index=1,
                        reporter_pattern="metric-a",
                        plot_description="The attachment is the plot representing herd size.",
                        plot_path=plot_path,
                    )
                ],
                source_viz_artifact_source="fallback",
            )
        },
        prompts=load_prompts_config(REPO_ROOT / "configs" / "prompts.yaml"),
        model_specs=[DoESmokeModelSpec(model_id="kimi_k2_5", provider="openrouter", model="moonshotai/kimi-k2.5")],
        output_root=tmp_path / "out",
        prompt_variants=(
            DoESmokePromptVariant(variant_id="none", enabled_style_features=()),
            DoESmokePromptVariant(variant_id="role", enabled_style_features=("role",)),
        ),
        repetitions=(1,),
    )
    _assert_matches_snapshot("doe_smoke", tmp_path / "out", tmp_path)


def _full_case_input(tmp_path: Path) -> FullCaseSmokeInput:
    csv_path, parameters_path, documentation_path = _write_simulation(tmp_path)
    plot_path = tmp_path / "1.png"
    plot_path.write_bytes(b"png")
    return FullCaseSmokeInput(
        abm="grazing",
        csv_path=csv_path,
        parameters_path=parameters_path,
        documentation_path=documentation_path,
        plots=(
            FullCasePlotInput(
                plot_index=1,
                reporter_pattern="metric-a",
                plot_description="This plot represents herd size.",
                plot_path=plot_path,
            ),
        ),
    )


def test_full_case_outputs(tmp_path: Path) -> None:
    result = run_full_case_smoke(
        case_input=_full_case_input(tmp_path),
        adapter=_EchoingAdapter(structured=True),
        model=MODEL,
        output_root=tmp_path / "out",
        evidence_mode="plot+table",
        prompt_variant="role",
        max_tokens=128,
    )
    assert result.success
    _assert_matches_snapshot("full_case", tmp_path / "out", tmp_path)


def test_full_case_matrix_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "distill_abm.pipeline.full_case_matrix_smoke.resolve_parallel_case_workers", lambda _provider: 1
    )
    result = run_full_case_matrix_smoke(
        case_input=_full_case_input(tmp_path),
        adapter=_EchoingAdapter(structured=True),
        model=MODEL,
        output_root=tmp_path / "out",
        cases=(
            FullCaseMatrixCaseSpec(
                case_id="01_grazing_role_plot_rep1",
                abm="grazing",
                evidence_mode="plot",
                prompt_variant="role",
                repetition=1,
            ),
            FullCaseMatrixCaseSpec(
                case_id="02_grazing_role_table_rep1",
                abm="grazing",
                evidence_mode="table",
                prompt_variant="role",
                repetition=1,
            ),
        ),
        max_tokens=128,
    )
    assert result.success
    _assert_matches_snapshot("full_case_matrix", tmp_path / "out", tmp_path)


def test_pipeline_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    csv_path, parameters_path, documentation_path = _write_simulation(tmp_path)

    def write_fake_plot(*, output_dir: Path, **_: object) -> list[Path]:
        plot_path = output_dir / "plot_1.png"
        plot_path.write_bytes(b"png")
        return [plot_path]

    monkeypatch.setattr(run_module, "plot_metric_bundles", write_fake_plot)
    monkeypatch.setattr(run_module, "score_summary", _score_from_text)
    monkeypatch.setattr(run_module.helpers, "summarize_with_bart", lambda text: f"bart summary: {text}")
    monkeypatch.setattr(run_module.helpers, "summarize_with_bert", lambda text: f"bert summary: {text}")
    run_module.run_pipeline(
        inputs=run_module.PipelineInputs(
            csv_path=csv_path,
            parameters_path=parameters_path,
            documentation_path=documentation_path,
            output_dir=tmp_path / "out",
            model=MODEL,
            metric_pattern="metric-a",
            metric_description="herd size",
            summarizers=("bart", "bert"),
        ),
        prompts=PromptsConfig(
            context_prompt="Context {parameters} {documentation}",
            trend_prompt="Trend {description} {context}",
            style_features={"role": "ROLE"},
        ),
        adapter=_EchoingAdapter(),
    )
    _assert_matches_snapshot("pipeline", tmp_path / "out", tmp_path)


def test_run_signature_is_stable() -> None:
    """A changed signature would silently stop existing runs from resuming. /dev/null gives fixed, empty inputs."""
    signature = build_run_signature(
        inputs=run_module.PipelineInputs(
            csv_path=Path("/dev/null"),
            parameters_path=Path("/dev/null"),
            documentation_path=Path("/dev/null"),
            output_dir=Path("/golden/out"),
            model=MODEL,
            metric_pattern="metric-a",
            metric_description="herd size",
        ),
        prompts=PromptsConfig(
            context_prompt="context", trend_prompt="trend", coverage_eval_prompt="c", faithfulness_eval_prompt="f"
        ),
        adapter=_EchoingAdapter(),
    )
    assert signature == "c097f15d86ab4b929abaca288ca3f80d0121ae472b6e7a201b96494a22f00785"


def test_ingest_outputs_for_repository_model(tmp_path: Path) -> None:
    result = run_ingest_smoke_suite(
        abm_models={"milk_consumption": REPO_ROOT / "data" / "abms" / "milk_consumption" / "milk_consumption.nlogo"},
        output_root=tmp_path / "out",
    )
    assert result.success
    _assert_matches_snapshot("ingest", tmp_path / "out", tmp_path)
