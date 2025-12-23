"""API routes for query explanation and reasoning visualization."""

from typing import Any, Dict, List, Optional
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, status
from pydantic import BaseModel, Field
import structlog

from src.services.query_tracer import get_query_tracer, QueryTrace, TraceStepType
from src.services.path_retriever import get_path_retriever
from src.services.path_ranker import get_path_ranker
from src.services.path_interpreter import get_path_interpreter
from src.services.question_analyzer import get_question_analyzer
from src.services.context_aggregator import get_context_aggregator
from src.services.hybrid_search import get_hybrid_search, SearchMode
from src.services.answer_generator import get_answer_generator

router = APIRouter()
logger = structlog.get_logger()


# ============================================================================
# REQUEST/RESPONSE MODELS
# ============================================================================

class ExplainRequest(BaseModel):
    """Request to explain a query."""
    question: str = Field(
        ...,
        min_length=5,
        max_length=1000,
        description="Natural language question to explain",
    )
    creative_id: Optional[UUID] = Field(
        default=None,
        description="Optional creative ID to focus on",
    )
    include_paths: bool = Field(
        default=True,
        description="Include reasoning paths in explanation",
    )
    include_context: bool = Field(
        default=True,
        description="Include aggregated context",
    )
    max_paths: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Maximum paths to include",
    )


class PathExplanation(BaseModel):
    """Explanation of a reasoning path."""
    path_string: str
    insight: str
    insight_type: str
    relevance_score: float
    explanation: str


class QueryExplanation(BaseModel):
    """Full explanation of a query."""
    question: str
    question_analysis: Dict[str, Any]
    search_mode: str
    reasoning_paths: List[PathExplanation]
    context_sources: List[str]
    answer: str
    confidence: float
    grounding_score: float
    execution_trace: Optional[Dict[str, Any]] = None


class TraceResponse(BaseModel):
    """Response containing trace information."""
    trace_id: str
    summary: Dict[str, Any]
    steps: List[Dict[str, Any]]
    step_breakdown: Dict[str, float]


# ============================================================================
# ENDPOINTS
# ============================================================================

@router.post("/explain", response_model=QueryExplanation)
async def explain_query(request: ExplainRequest):
    """
    Explain how a query is processed and answered.

    This endpoint shows:
    1. How the question is analyzed (intent, entities)
    2. Which search mode is selected (global/local/hybrid)
    3. What reasoning paths were found
    4. How context was aggregated
    5. How the answer was generated and grounded

    Use this to understand the reasoning behind answers and debug issues.
    """
    tracer = get_query_tracer()
    trace_id = tracer.start_trace(request.question, "explain")

    try:
        # Step 1: Analyze the question
        step = tracer.start_step(
            TraceStepType.QUESTION_ANALYSIS,
            "Analyze Question",
            {"question": request.question},
        )

        analyzer = get_question_analyzer()
        analysis = await analyzer.analyze(request.question)

        tracer.complete_step(step, {
            "intent": analysis.intent.value,
            "entities": len(analysis.entities),
            "is_global": analysis.is_global,
        })

        # Step 2: Execute search
        step = tracer.start_step(
            TraceStepType.SEARCH_MODE_CLASSIFICATION,
            "Execute Hybrid Search",
        )

        hybrid_search = get_hybrid_search()
        search_result = await hybrid_search.search(
            question=request.question,
            creative_id=str(request.creative_id) if request.creative_id else None,
        )

        tracer.complete_step(step, {
            "mode": search_result.search_mode.value,
            "communities_found": search_result.communities_used,
            "nodes_found": search_result.nodes_visited,
        })

        # Step 3: Get reasoning paths
        reasoning_paths = []
        if request.include_paths:
            step = tracer.start_step(
                TraceStepType.PATH_RETRIEVAL,
                "Retrieve Reasoning Paths",
            )

            retriever = get_path_retriever()
            paths = await retriever.find_paths_for_question(
                question=request.question,
                creative_id=str(request.creative_id) if request.creative_id else None,
                max_paths=request.max_paths,
            )

            tracer.complete_step(step, {"paths_found": len(paths)})

            # Rank paths
            if paths:
                step = tracer.start_step(
                    TraceStepType.PATH_RANKING,
                    "Rank Paths",
                )

                ranker = get_path_ranker()
                ranked = await ranker.rank_paths(
                    paths=paths,
                    question=request.question,
                    top_k=request.max_paths,
                )

                tracer.complete_step(step, {"ranked_paths": len(ranked)})

                # Interpret paths
                step = tracer.start_step(
                    TraceStepType.PATH_INTERPRETATION,
                    "Interpret Paths",
                )

                interpreter = get_path_interpreter()
                interpretations = await interpreter.interpret_ranked_paths(
                    ranked_paths=ranked,
                    question=request.question,
                    max_insights=request.max_paths,
                )

                for ranked_path, insight in interpretations:
                    reasoning_paths.append(PathExplanation(
                        path_string=ranked_path.path.to_string(),
                        insight=insight.insight_text,
                        insight_type=insight.insight_type,
                        relevance_score=ranked_path.score,
                        explanation=ranked_path.explanation,
                    ))

                tracer.complete_step(step, {"insights": len(reasoning_paths)})

        # Step 4: Aggregate context
        context_sources = search_result.reasoning.copy() if search_result.reasoning else []

        if request.include_context:
            step = tracer.start_step(
                TraceStepType.CONTEXT_AGGREGATION,
                "Aggregate Context",
            )

            aggregator = get_context_aggregator()
            context = await aggregator.aggregate(
                question=request.question,
                global_context=search_result.global_context,
                local_results=search_result.local_results,
            )

            context_sources = context.sources_used

            tracer.complete_step(step, {
                "sources": context_sources,
                "confidence": context.confidence,
            })

        # Step 5: Generate grounded answer
        step = tracer.start_step(
            TraceStepType.ANSWER_GENERATION,
            "Generate Answer",
        )

        generator = get_answer_generator()
        aggregator = get_context_aggregator()

        # Re-aggregate for answer generation
        context = await aggregator.aggregate(
            question=request.question,
            global_context=search_result.global_context,
            local_results=search_result.local_results,
        )

        grounded_answer = await generator.generate(
            question=request.question,
            context=context,
        )

        tracer.complete_step(step, {
            "confidence": grounded_answer.confidence,
            "grounding": grounded_answer.grounding_score,
            "citations": len(grounded_answer.citations),
        })

        # Complete trace
        trace = tracer.complete_trace(
            answer=grounded_answer.answer,
            confidence=grounded_answer.confidence,
            trace_id=trace_id,
        )

        return QueryExplanation(
            question=request.question,
            question_analysis={
                "intent": analysis.intent.value,
                "intent_confidence": analysis.intent_confidence,
                "entities": [
                    {"text": e.text, "type": e.entity_type}
                    for e in analysis.entities
                ],
                "is_global": analysis.is_global,
                "is_specific": analysis.is_specific,
                "temporal_scope": analysis.temporal_scope.value,
                "required_fields": analysis.required_fields,
                "schema_coverage": analysis.schema_coverage.coverage_percentage if analysis.schema_coverage else 1.0,
            },
            search_mode=search_result.search_mode.value,
            reasoning_paths=reasoning_paths,
            context_sources=context_sources,
            answer=grounded_answer.answer,
            confidence=grounded_answer.confidence,
            grounding_score=grounded_answer.grounding_score,
            execution_trace=trace.to_dict() if trace else None,
        )

    except Exception as e:
        logger.error(f"Explain query failed: {e}")
        tracer.fail_trace(str(e), trace_id=trace_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Explanation failed: {str(e)}",
        )


@router.get("/explain/trace/{trace_id}", response_model=TraceResponse)
async def get_trace(trace_id: str):
    """
    Get the execution trace for a previous query.

    Traces include:
    - Each step in the pipeline
    - Timing information
    - Input/output summaries
    - Success/failure status
    """
    tracer = get_query_tracer()
    trace = tracer.get_trace(trace_id)

    if not trace:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Trace {trace_id} not found",
        )

    return TraceResponse(
        trace_id=trace.trace_id,
        summary=trace.get_summary(),
        steps=[s.to_dict() for s in trace.steps],
        step_breakdown=trace.get_step_breakdown(),
    )


@router.get("/explain/traces", response_model=List[Dict[str, Any]])
async def list_recent_traces(
    limit: int = Query(default=10, ge=1, le=50, description="Number of traces to return"),
):
    """
    List recent query traces.

    Returns summaries of the most recent queries, useful for:
    - Debugging
    - Performance monitoring
    - Understanding query patterns
    """
    tracer = get_query_tracer()
    return tracer.get_recent_traces(limit=limit)


@router.get("/explain/performance", response_model=Dict[str, Any])
async def get_performance_stats():
    """
    Get aggregate performance statistics from query traces.

    Includes:
    - Average query duration
    - Success rate
    - Step-by-step timing breakdown
    - Slowest steps
    """
    tracer = get_query_tracer()
    return tracer.get_performance_stats()


@router.post("/explain/clear-traces")
async def clear_traces():
    """Clear all stored traces."""
    tracer = get_query_tracer()
    count = tracer.clear_traces()
    return {"status": "success", "cleared": count}


@router.post("/explain/paths", response_model=List[Dict[str, Any]])
async def get_reasoning_paths(
    question: str = Query(..., description="Question to find paths for"),
    creative_id: Optional[str] = Query(default=None, description="Optional creative ID"),
    max_paths: int = Query(default=20, ge=1, le=100, description="Maximum paths"),
    max_hops: int = Query(default=3, ge=1, le=5, description="Maximum path length"),
):
    """
    Get reasoning paths for a question without generating an answer.

    Useful for understanding what connections exist in the knowledge graph
    that are relevant to a question.
    """
    retriever = get_path_retriever()

    try:
        paths = await retriever.find_paths_for_question(
            question=question,
            creative_id=creative_id,
            max_paths=max_paths,
            max_hops=max_hops,
        )

        ranker = get_path_ranker()
        ranked = await ranker.rank_paths(
            paths=paths,
            question=question,
            top_k=max_paths,
        )

        return [
            {
                "path": r.path.to_string(),
                "path_details": r.path.to_dict(),
                "score": r.score,
                "length": r.path.length,
                "explanation": r.explanation,
                "scores": {
                    "length": r.length_score,
                    "semantic": r.semantic_score,
                    "edge": r.edge_score,
                    "node": r.node_score,
                    "amplifier": r.amplifier_bonus,
                },
            }
            for r in ranked
        ]

    except Exception as e:
        logger.error(f"Failed to get reasoning paths: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Path retrieval failed: {str(e)}",
        )


@router.get("/explain/search-mode")
async def analyze_search_mode(
    question: str = Query(..., description="Question to analyze"),
):
    """
    Analyze what search mode would be used for a question.

    Returns the classification (global/local/hybrid) and reasoning.
    """
    hybrid_search = get_hybrid_search()

    try:
        mode, confidence, reasoning = await hybrid_search.classify_question(question)

        return {
            "question": question,
            "search_mode": mode.value,
            "confidence": confidence,
            "reasoning": reasoning,
            "description": {
                SearchMode.GLOBAL.value: "High-level trends and patterns across many creatives",
                SearchMode.LOCAL.value: "Specific creative details or narrow queries",
                SearchMode.HYBRID.value: "Combination of both global context and specific examples",
            }.get(mode.value, "Unknown"),
        }

    except Exception as e:
        logger.error(f"Failed to analyze search mode: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Analysis failed: {str(e)}",
        )


@router.get("/explain/question-analysis")
async def analyze_question(
    question: str = Query(..., description="Question to analyze"),
):
    """
    Analyze a question's intent, entities, and answerability.

    Returns detailed breakdown without executing the query.
    """
    analyzer = get_question_analyzer()

    try:
        analysis = await analyzer.analyze(question)

        return {
            "question": question,
            "analysis": analysis.to_dict(),
            "schema_coverage": {
                "can_answer": analysis.schema_coverage.can_answer if analysis.schema_coverage else True,
                "coverage": analysis.schema_coverage.coverage_percentage if analysis.schema_coverage else 1.0,
                "covered_fields": analysis.schema_coverage.covered_fields if analysis.schema_coverage else [],
                "missing_fields": analysis.schema_coverage.missing_fields if analysis.schema_coverage else [],
                "suggestions": analysis.schema_coverage.suggestions if analysis.schema_coverage else [],
            },
            "strategy": await analyzer.get_search_strategy(analysis),
        }

    except Exception as e:
        logger.error(f"Failed to analyze question: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Analysis failed: {str(e)}",
        )

