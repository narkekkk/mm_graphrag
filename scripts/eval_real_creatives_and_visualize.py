#!/usr/bin/env python3
"""Run paper-flow evaluation on real local creatives and generate visual reports.

This script avoids Postgres dependencies by running the core paper modules directly:
VisionAnalyzer -> CreativePreprocessor -> Text2KG -> Img2Graph -> CMEL.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import mimetypes
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import matplotlib.pyplot as plt
import pandas as pd

from src.models.semantic_graph import GraphEdge
from src.services.creative_preprocessor import get_creative_preprocessor
from src.services.cross_modal_linker import get_cross_modal_linker
from src.services.img2graph_builder import get_img2graph_builder
from src.services.text2kg_builder import get_text2kg_builder
from src.services.vision_analyzer import get_vision_analyzer


VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
ANALYZE_TIMEOUT_S = 220
IMG2GRAPH_TIMEOUT_S = 180
CMEL_TIMEOUT_S = 180


RELATION_MAPPING = {
    "LOCATED_IN": "LOCATED_IN",
    "NEXT_TO": "NEXT_TO",
    "IN_FRONT_OF": "IN_FRONT_OF",
    "ABOVE": "ABOVE",
    "BELOW": "BELOW",
    "HOLDS": "HOLDS",
    "USES": "USES",
    "POINTS_TO": "POINTS_TO",
    "LOOKS_AT": "LOOKS_AT",
    "WEARS": "WEARS",
    "SPEAKS_ABOUT": "SPEAKS_ABOUT",
    "DEMONSTRATES": "DEMONSTRATES",
    "PROMOTES": "PROMOTES",
    "EVOKES": "EVOKES",
    "LEADS_TO": "LEADS_TO",
    "FOLLOWS": "APPEARS_AFTER",
    "SUPPORTED_BY": "DEMONSTRATES",
    "APPEARS_BEFORE": "APPEARS_BEFORE",
    "APPEARS_AFTER": "APPEARS_AFTER",
    "APPEARS_WITH": "APPEARS_WITH",
    "BELONGS_TO_BRAND": "BELONGS_TO_BRAND",
    "SHOWS_LOGO": "SHOWS_LOGO",
}


@dataclass
class EvalRow:
    creative_id: str
    file_name: str
    file_path: str
    status: str
    error: str = ""
    size_bytes: int = 0
    duration_s: float = 0.0
    total_runtime_s: float = 0.0
    stage_vision_s: float = 0.0
    stage_preprocess_s: float = 0.0
    stage_text2kg_s: float = 0.0
    stage_img2graph_s: float = 0.0
    stage_cmel_s: float = 0.0
    hooks: int = 0
    speakers: int = 0
    objects: int = 0
    scenarios: int = 0
    contexts: int = 0
    ctas: int = 0
    emotions: int = 0
    text_chunks: int = 0
    feature_blocks: int = 0
    text_entities: int = 0
    text_relations: int = 0
    image_entities: int = 0
    image_relations: int = 0
    block_links: int = 0
    cmel_aligned: int = 0
    cmel_enhanced: int = 0
    has_global_entity: bool = False
    block_link_rate: float = 0.0
    cmel_alignment_rate: float = 0.0
    mmkg_quality_score: float = 0.0


def _guess_mime(path: Path) -> str:
    guessed, _ = mimetypes.guess_type(str(path))
    if guessed:
        return guessed
    return "video/mp4"


def _collect_files(input_dirs: Iterable[Path]) -> List[Path]:
    files: List[Path] = []
    for input_dir in input_dirs:
        if not input_dir.exists():
            continue
        for p in sorted(input_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS:
                files.append(p)
    return files


def _safe_duration_seconds(video_data: bytes) -> float:
    try:
        import cv2
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=True) as tmp:
            tmp.write(video_data)
            tmp.flush()
            cap = cv2.VideoCapture(tmp.name)
            if not cap.isOpened():
                return 0.0
            fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
            total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
            cap.release()
            if fps <= 0:
                return 0.0
            return float(total_frames / fps)
    except Exception:
        return 0.0


def _to_graph_edges(relations: List[Dict[str, Any]]) -> List[GraphEdge]:
    edges: List[GraphEdge] = []
    for rel in relations:
        rel_type = RELATION_MAPPING.get((rel.get("relation") or "").upper(), "APPEARS_WITH")
        edges.append(
            GraphEdge(
                source=rel.get("source", ""),
                target=rel.get("target", ""),
                relation=rel_type,
                weight=float(rel.get("weight", 1.0) or 1.0),
                description=rel.get("description"),
            )
        )
    return edges


async def _with_timeout(coro: Any, timeout_s: int, stage: str) -> Any:
    try:
        return await asyncio.wait_for(coro, timeout=timeout_s)
    except asyncio.TimeoutError as exc:
        raise TimeoutError(f"{stage} exceeded timeout={timeout_s}s") from exc


async def evaluate_creative(path: Path, idx: int, use_fast_mode: bool = True) -> EvalRow:
    creative_id = f"real_eval_{idx}_{path.stem[:24]}"
    row = EvalRow(
        creative_id=creative_id,
        file_name=path.name,
        file_path=str(path),
        status="ok",
        size_bytes=path.stat().st_size,
    )

    vision = get_vision_analyzer()
    preprocessor = get_creative_preprocessor()
    text2kg = get_text2kg_builder()
    img2graph = get_img2graph_builder()
    linker = get_cross_modal_linker()

    try:
        video_data = path.read_bytes()
        row.duration_s = _safe_duration_seconds(video_data)
        mime_type = _guess_mime(path)

        t0 = time.perf_counter()
        extracted_assets = await _with_timeout(
            vision.analyze_video(
                video_data,
                mime_type=mime_type,
                use_fast_mode=use_fast_mode,
            ),
            timeout_s=ANALYZE_TIMEOUT_S,
            stage="vision_analyze",
        )
        t1 = time.perf_counter()
        row.stage_vision_s = t1 - t0

        row.hooks = len(extracted_assets.hooks)
        row.speakers = len(extracted_assets.speakers)
        row.objects = len(extracted_assets.objects)
        row.scenarios = len(extracted_assets.scenarios)
        row.contexts = len(extracted_assets.contexts)
        row.ctas = len(extracted_assets.ctas)
        row.emotions = len(extracted_assets.emotions)

        # NOTE: pass visual_data=None to avoid current runtime incompatibility
        # in VideoProcessor.extract_keyframes signature during preprocessing.
        preprocessed = await preprocessor.preprocess(
            creative_id=creative_id,
            extracted_assets=extracted_assets,
            visual_data=None,
            mime_type=mime_type,
        )
        t2 = time.perf_counter()
        row.stage_preprocess_s = t2 - t1
        row.text_chunks = len(preprocessed.text_chunks)
        row.feature_blocks = len(preprocessed.feature_blocks)

        text_kg = await text2kg.build(
            creative_id=creative_id,
            text_chunks=preprocessed.text_chunks,
            extracted_assets=extracted_assets,
        )
        t3 = time.perf_counter()
        row.stage_text2kg_s = t3 - t2
        row.text_entities = len(text_kg.get("entities", []))
        row.text_relations = len(text_kg.get("relations", []))

        image_kg = await _with_timeout(
            img2graph.build(
                creative_id=creative_id,
                feature_blocks=preprocessed.feature_blocks,
                extracted_assets=extracted_assets,
            ),
            timeout_s=IMG2GRAPH_TIMEOUT_S,
            stage="img2graph",
        )
        t4 = time.perf_counter()
        row.stage_img2graph_s = t4 - t3
        row.image_entities = len(image_kg.get("entities", []))
        row.image_relations = len(image_kg.get("relations", []))
        row.block_links = len(image_kg.get("block_links", []))

        scene_nodes_for_cmel = [
            {
                "id": entity["id"],
                "type": entity.get("type", "object"),
                "label": entity.get("label", ""),
                "attributes": entity.get("attributes", {}),
            }
            for entity in image_kg.get("entities", [])
        ]
        text_nodes_for_cmel = [
            {
                "id": entity["id"],
                "type": entity.get("type", "text"),
                "content": entity.get("description", ""),
            }
            for entity in text_kg.get("entities", [])
        ]
        cmel_edges = _to_graph_edges(text_kg.get("relations", []))
        cmel_edges.extend(_to_graph_edges(image_kg.get("relations", [])))

        cmel_result = await _with_timeout(
            linker.link_creative_enhanced(
                creative_id=creative_id,
                scene_nodes=scene_nodes_for_cmel,
                text_nodes=text_nodes_for_cmel,
                existing_relations=cmel_edges,
                context_chunks="\n".join(chunk.text for chunk in preprocessed.text_chunks),
                scene_metadata=image_kg.get("global_entity"),
            ),
            timeout_s=CMEL_TIMEOUT_S,
            stage="cmel",
        )
        t5 = time.perf_counter()
        row.stage_cmel_s = t5 - t4

        row.cmel_aligned = len(cmel_result.aligned_pairs)
        row.cmel_enhanced = len(cmel_result.enhanced_entities)
        row.has_global_entity = cmel_result.global_entity is not None
        row.block_link_rate = (
            row.block_links / max(1, row.feature_blocks) if row.feature_blocks else 0.0
        )
        row.cmel_alignment_rate = (
            row.cmel_aligned / max(1, row.image_entities) if row.image_entities else 0.0
        )
        row.mmkg_quality_score = min(
            1.0,
            (0.65 * row.cmel_alignment_rate) + (0.35 * row.block_link_rate),
        )
        row.total_runtime_s = t5 - t0
        return row
    except Exception as exc:
        row.status = "error"
        row.error = f"{type(exc).__name__}: {exc}"
        return row


def _save_visualizations(df: pd.DataFrame, output_dir: Path) -> Dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, str] = {}

    success = df[df["status"] == "ok"].copy()
    if success.empty:
        fig = plt.figure(figsize=(10, 4))
        plt.title("No successful evaluations")
        plt.text(0.01, 0.6, "All runs failed. Check CSV for errors.", fontsize=11)
        plt.axis("off")
        no_data_path = output_dir / "evaluation_overview.png"
        fig.savefig(no_data_path, bbox_inches="tight", dpi=160)
        plt.close(fig)
        paths["overview"] = str(no_data_path)
        return paths

    success = success.sort_values("mmkg_quality_score", ascending=False)
    names = success["file_name"].tolist()

    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    axes[0].bar(names, success["mmkg_quality_score"], color="#2E86AB")
    axes[0].set_title("MMKG Quality Score by Creative")
    axes[0].set_ylabel("quality score")
    axes[0].set_ylim(0, 1.05)
    axes[0].tick_params(axis="x", rotation=45, labelsize=8)

    axes[1].scatter(
        success["block_link_rate"],
        success["cmel_alignment_rate"],
        s=(success["feature_blocks"].clip(lower=1) * 6),
        c=success["mmkg_quality_score"],
        cmap="viridis",
        alpha=0.85,
    )
    axes[1].set_title("Block-Link Rate vs CMEL Alignment Rate")
    axes[1].set_xlabel("block_link_rate")
    axes[1].set_ylabel("cmel_alignment_rate")
    axes[1].set_xlim(0, 1.05)
    axes[1].set_ylim(0, 1.05)

    for _, r in success.iterrows():
        axes[1].annotate(
            r["file_name"][:18],
            (r["block_link_rate"], r["cmel_alignment_rate"]),
            fontsize=7,
            alpha=0.8,
        )

    fig.tight_layout()
    overview_path = output_dir / "evaluation_overview.png"
    fig.savefig(overview_path, bbox_inches="tight", dpi=160)
    plt.close(fig)
    paths["overview"] = str(overview_path)

    stage_cols = [
        "stage_vision_s",
        "stage_preprocess_s",
        "stage_text2kg_s",
        "stage_img2graph_s",
        "stage_cmel_s",
    ]
    stage_colors = ["#5BC0EB", "#9BC53D", "#FDE74C", "#FA7921", "#E55934"]
    fig2, ax2 = plt.subplots(figsize=(14, 6))
    bottom = pd.Series([0.0] * len(success), index=success.index)
    for col, color in zip(stage_cols, stage_colors):
        ax2.bar(success["file_name"], success[col], bottom=bottom, label=col, color=color)
        bottom = bottom + success[col]

    ax2.set_title("Stage Runtime Breakdown (seconds)")
    ax2.set_ylabel("seconds")
    ax2.tick_params(axis="x", rotation=45, labelsize=8)
    ax2.legend(loc="upper right", fontsize=8)
    fig2.tight_layout()
    latency_path = output_dir / "stage_runtime_breakdown.png"
    fig2.savefig(latency_path, bbox_inches="tight", dpi=160)
    plt.close(fig2)
    paths["latency"] = str(latency_path)

    return paths


def _build_summary(df: pd.DataFrame, files_used: List[Path], visual_paths: Dict[str, str]) -> Dict[str, Any]:
    ok = df[df["status"] == "ok"]
    summary: Dict[str, Any] = {
        "timestamp_utc": datetime.utcnow().isoformat(),
        "total_files": len(files_used),
        "ok": int((df["status"] == "ok").sum()),
        "errors": int((df["status"] == "error").sum()),
        "visualizations": visual_paths,
    }
    if not ok.empty:
        summary["averages"] = {
            "mmkg_quality_score": float(ok["mmkg_quality_score"].mean()),
            "cmel_alignment_rate": float(ok["cmel_alignment_rate"].mean()),
            "block_link_rate": float(ok["block_link_rate"].mean()),
            "runtime_s": float(ok["total_runtime_s"].mean()),
            "text_entities": float(ok["text_entities"].mean()),
            "image_entities": float(ok["image_entities"].mean()),
            "feature_blocks": float(ok["feature_blocks"].mean()),
        }
        top = ok.sort_values("mmkg_quality_score", ascending=False).head(3)
        summary["top_by_quality"] = [
            {
                "file_name": r["file_name"],
                "mmkg_quality_score": float(r["mmkg_quality_score"]),
                "cmel_alignment_rate": float(r["cmel_alignment_rate"]),
                "block_link_rate": float(r["block_link_rate"]),
            }
            for _, r in top.iterrows()
        ]
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate paper-flow on real local creatives and visualize results.")
    parser.add_argument(
        "--input-dir",
        action="append",
        dest="input_dirs",
        default=None,
        help="Input directory with real creative videos (repeatable).",
    )
    parser.add_argument("--limit", type=int, default=3, help="Number of video files to evaluate.")
    parser.add_argument(
        "--output-dir",
        default="reports/real_creatives_eval",
        help="Output directory for CSV, JSON summary, and visualizations.",
    )
    parser.add_argument(
        "--full-video-mode",
        action="store_true",
        help="Use full-video Gemini mode (slower). Default is fast keyframe mode.",
    )
    return parser.parse_args()


async def main_async() -> None:
    args = parse_args()
    default_inputs = [
        Path("test creatives 1"),
        Path("test creatives 2"),
        Path("test creatives 3"),
    ]
    input_dirs = [Path(p) for p in args.input_dirs] if args.input_dirs else default_inputs
    files = _collect_files(input_dirs)
    if not files:
        raise SystemExit("No video files found in input directories.")

    files = files[: max(1, args.limit)]
    print(f"Evaluating {len(files)} file(s)")
    for f in files:
        print(f"  - {f}")

    rows: List[EvalRow] = []
    for idx, path in enumerate(files, start=1):
        print(f"[{idx}/{len(files)}] Processing {path.name} ...")
        row = await evaluate_creative(
            path=path,
            idx=idx,
            use_fast_mode=not args.full_video_mode,
        )
        rows.append(row)
        print(
            f"    status={row.status} "
            f"quality={row.mmkg_quality_score:.3f} "
            f"aligned={row.cmel_aligned} "
            f"blocks={row.feature_blocks} "
            f"runtime={row.total_runtime_s:.2f}s"
        )
        if row.status == "error":
            print(f"    error={row.error}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([asdict(r) for r in rows])
    csv_path = output_dir / "evaluation_results.csv"
    df.to_csv(csv_path, index=False)

    visual_paths = _save_visualizations(df, output_dir)
    summary = _build_summary(df, files, visual_paths)
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nDone.")
    print(f"CSV: {csv_path}")
    print(f"Summary: {summary_path}")
    for key, path in visual_paths.items():
        print(f"{key}: {path}")


def main() -> None:
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
