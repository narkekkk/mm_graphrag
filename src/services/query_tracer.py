"""
Query Tracer Service for debugging and observability.

Logs each step of the query pipeline with timing information
and intermediate results for debugging and performance analysis.
"""

import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

import structlog

from src.core.config import get_settings

settings = get_settings()
logger = structlog.get_logger()


class TraceStepType(str, Enum):
    """Types of trace steps in the pipeline."""
    QUESTION_ANALYSIS = "question_analysis"
    QUERY_REWRITE = "query_rewrite"
    SEARCH_MODE_CLASSIFICATION = "search_mode_classification"
    GLOBAL_SEARCH = "global_search"
    LOCAL_SEARCH = "local_search"
    PATH_RETRIEVAL = "path_retrieval"
    PATH_RANKING = "path_ranking"
    PATH_INTERPRETATION = "path_interpretation"
    CONTEXT_AGGREGATION = "context_aggregation"
    ANSWER_GENERATION = "answer_generation"
    CROSS_MODAL_RETRIEVAL = "cross_modal_retrieval"
    GROUNDING_VALIDATION = "grounding_validation"
    CACHE_HIT = "cache_hit"
    CACHE_MISS = "cache_miss"
    ERROR = "error"


@dataclass
class TraceStep:
    """A single step in the query trace."""
    step_type: TraceStepType
    step_name: str
    start_time: float
    end_time: float = 0.0
    duration_ms: float = 0.0
    input_data: Optional[Dict[str, Any]] = None
    output_data: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    success: bool = True
    error_message: Optional[str] = None

    def complete(self, output_data: Optional[Dict[str, Any]] = None) -> None:
        """Mark step as complete."""
        self.end_time = time.time()
        self.duration_ms = (self.end_time - self.start_time) * 1000
        self.output_data = output_data

    def fail(self, error_message: str) -> None:
        """Mark step as failed."""
        self.end_time = time.time()
        self.duration_ms = (self.end_time - self.start_time) * 1000
        self.success = False
        self.error_message = error_message

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_type": self.step_type.value,
            "step_name": self.step_name,
            "duration_ms": round(self.duration_ms, 2),
            "success": self.success,
            "error_message": self.error_message,
            "input_summary": self._summarize(self.input_data),
            "output_summary": self._summarize(self.output_data),
            "metadata": self.metadata,
        }

    def _summarize(self, data: Optional[Dict]) -> Optional[Dict]:
        """Create a summary of data (truncating large values)."""
        if data is None:
            return None

        summary = {}
        for key, value in data.items():
            if isinstance(value, str) and len(value) > 200:
                summary[key] = value[:200] + "..."
            elif isinstance(value, list):
                summary[key] = f"[{len(value)} items]"
            elif isinstance(value, dict):
                summary[key] = f"{{...}} ({len(value)} keys)"
            else:
                summary[key] = value

        return summary


@dataclass
class QueryTrace:
    """Complete trace of a query execution."""
    trace_id: str
    query: str
    pipeline_type: str
    started_at: datetime
    completed_at: Optional[datetime] = None
    steps: List[TraceStep] = field(default_factory=list)
    total_duration_ms: float = 0.0
    final_answer: Optional[str] = None
    final_confidence: float = 0.0
    success: bool = True
    error_message: Optional[str] = None

    def add_step(self, step: TraceStep) -> None:
        """Add a completed step to the trace."""
        self.steps.append(step)

    def complete(
        self,
        answer: Optional[str] = None,
        confidence: float = 0.0,
    ) -> None:
        """Mark the trace as complete."""
        self.completed_at = datetime.now()
        self.total_duration_ms = sum(s.duration_ms for s in self.steps)
        self.final_answer = answer
        self.final_confidence = confidence

    def fail(self, error_message: str) -> None:
        """Mark the trace as failed."""
        self.completed_at = datetime.now()
        self.total_duration_ms = sum(s.duration_ms for s in self.steps)
        self.success = False
        self.error_message = error_message

    def get_summary(self) -> Dict[str, Any]:
        """Get a summary of the trace."""
        return {
            "trace_id": self.trace_id,
            "query": self.query[:100] + "..." if len(self.query) > 100 else self.query,
            "pipeline_type": self.pipeline_type,
            "started_at": self.started_at.isoformat(),
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "total_duration_ms": round(self.total_duration_ms, 2),
            "step_count": len(self.steps),
            "success": self.success,
            "confidence": self.final_confidence,
        }

    def get_step_breakdown(self) -> Dict[str, float]:
        """Get timing breakdown by step type."""
        breakdown: Dict[str, float] = {}
        for step in self.steps:
            key = step.step_type.value
            breakdown[key] = breakdown.get(key, 0.0) + step.duration_ms
        return breakdown

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "query": self.query,
            "pipeline_type": self.pipeline_type,
            "started_at": self.started_at.isoformat(),
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "total_duration_ms": round(self.total_duration_ms, 2),
            "success": self.success,
            "error_message": self.error_message,
            "final_confidence": self.final_confidence,
            "steps": [s.to_dict() for s in self.steps],
            "step_breakdown": self.get_step_breakdown(),
        }


class QueryTracer:
    """
    Traces query execution through the pipeline.

    Key features:
    - Records timing for each pipeline step
    - Captures intermediate results
    - Provides debugging information
    - Supports performance analysis
    """

    def __init__(self, max_history: int = 100):
        self._max_history = max_history
        self._traces: Dict[str, QueryTrace] = {}
        self._current_trace: Optional[QueryTrace] = None

    def start_trace(
        self,
        query: str,
        pipeline_type: str,
    ) -> str:
        """
        Start a new query trace.

        Args:
            query: The query being executed
            pipeline_type: Type of pipeline being used

        Returns:
            Trace ID for reference
        """
        trace_id = str(uuid.uuid4())[:8]

        trace = QueryTrace(
            trace_id=trace_id,
            query=query,
            pipeline_type=pipeline_type,
            started_at=datetime.now(),
        )

        self._traces[trace_id] = trace
        self._current_trace = trace

        # Prune old traces
        self._prune_history()

        logger.debug(f"Started trace {trace_id} for query: {query[:50]}...")
        return trace_id

    def start_step(
        self,
        step_type: TraceStepType,
        step_name: str,
        input_data: Optional[Dict[str, Any]] = None,
        trace_id: Optional[str] = None,
    ) -> TraceStep:
        """
        Start a new step in the current trace.

        Args:
            step_type: Type of step
            step_name: Human-readable step name
            input_data: Input data for the step
            trace_id: Optional specific trace ID

        Returns:
            TraceStep object
        """
        step = TraceStep(
            step_type=step_type,
            step_name=step_name,
            start_time=time.time(),
            input_data=input_data,
        )

        return step

    def complete_step(
        self,
        step: TraceStep,
        output_data: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        trace_id: Optional[str] = None,
    ) -> None:
        """
        Complete a step and add it to the trace.

        Args:
            step: The step to complete
            output_data: Output data from the step
            metadata: Additional metadata
            trace_id: Optional specific trace ID
        """
        step.complete(output_data)
        if metadata:
            step.metadata = metadata

        trace = self._get_trace(trace_id)
        if trace:
            trace.add_step(step)

        logger.debug(
            f"Completed step {step.step_name}: {step.duration_ms:.1f}ms"
        )

    def fail_step(
        self,
        step: TraceStep,
        error_message: str,
        trace_id: Optional[str] = None,
    ) -> None:
        """Mark a step as failed."""
        step.fail(error_message)

        trace = self._get_trace(trace_id)
        if trace:
            trace.add_step(step)

        logger.warning(f"Step {step.step_name} failed: {error_message}")

    def complete_trace(
        self,
        answer: Optional[str] = None,
        confidence: float = 0.0,
        trace_id: Optional[str] = None,
    ) -> Optional[QueryTrace]:
        """
        Complete the current trace.

        Args:
            answer: Final answer generated
            confidence: Confidence score
            trace_id: Optional specific trace ID

        Returns:
            The completed QueryTrace
        """
        trace = self._get_trace(trace_id)
        if trace:
            trace.complete(answer, confidence)
            logger.info(
                f"Trace {trace.trace_id} completed: {trace.total_duration_ms:.1f}ms, "
                f"confidence: {confidence:.2f}"
            )
            return trace

        return None

    def fail_trace(
        self,
        error_message: str,
        trace_id: Optional[str] = None,
    ) -> Optional[QueryTrace]:
        """Mark the current trace as failed."""
        trace = self._get_trace(trace_id)
        if trace:
            trace.fail(error_message)
            logger.error(f"Trace {trace.trace_id} failed: {error_message}")
            return trace

        return None

    def get_trace(self, trace_id: str) -> Optional[QueryTrace]:
        """Get a specific trace by ID."""
        return self._traces.get(trace_id)

    def get_recent_traces(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get summaries of recent traces."""
        traces = sorted(
            self._traces.values(),
            key=lambda t: t.started_at,
            reverse=True,
        )[:limit]

        return [t.get_summary() for t in traces]

    def get_performance_stats(self) -> Dict[str, Any]:
        """Get aggregate performance statistics."""
        if not self._traces:
            return {"total_traces": 0}

        traces = list(self._traces.values())
        completed_traces = [t for t in traces if t.completed_at]

        if not completed_traces:
            return {"total_traces": len(traces), "completed": 0}

        # Calculate statistics
        durations = [t.total_duration_ms for t in completed_traces]
        confidences = [t.final_confidence for t in completed_traces if t.success]
        success_count = sum(1 for t in completed_traces if t.success)

        # Aggregate step timings
        step_timings: Dict[str, List[float]] = {}
        for trace in completed_traces:
            for step in trace.steps:
                step_type = step.step_type.value
                if step_type not in step_timings:
                    step_timings[step_type] = []
                step_timings[step_type].append(step.duration_ms)

        avg_step_timings = {
            k: sum(v) / len(v)
            for k, v in step_timings.items()
        }

        return {
            "total_traces": len(traces),
            "completed_traces": len(completed_traces),
            "success_rate": success_count / len(completed_traces) if completed_traces else 0,
            "avg_duration_ms": sum(durations) / len(durations),
            "min_duration_ms": min(durations),
            "max_duration_ms": max(durations),
            "avg_confidence": sum(confidences) / len(confidences) if confidences else 0,
            "avg_step_timings": avg_step_timings,
            "slowest_steps": sorted(
                avg_step_timings.items(),
                key=lambda x: x[1],
                reverse=True,
            )[:5],
        }

    def clear_traces(self) -> int:
        """Clear all traces and return count cleared."""
        count = len(self._traces)
        self._traces.clear()
        self._current_trace = None
        return count

    def _get_trace(self, trace_id: Optional[str]) -> Optional[QueryTrace]:
        """Get trace by ID or current trace."""
        if trace_id:
            return self._traces.get(trace_id)
        return self._current_trace

    def _prune_history(self) -> None:
        """Remove oldest traces if over limit."""
        if len(self._traces) > self._max_history:
            # Sort by start time and remove oldest
            traces = sorted(
                self._traces.items(),
                key=lambda x: x[1].started_at,
            )
            to_remove = len(traces) - self._max_history
            for trace_id, _ in traces[:to_remove]:
                del self._traces[trace_id]


class TracedPipelineWrapper:
    """
    Wrapper to add tracing to any pipeline method.

    Usage:
        tracer = get_query_tracer()
        traced = TracedPipelineWrapper(pipeline, tracer)

        # Use traced.method() instead of pipeline.method()
        result = await traced.query(question)  # Automatically traced
    """

    def __init__(self, pipeline: Any, tracer: QueryTracer):
        self._pipeline = pipeline
        self._tracer = tracer

    async def traced_query(
        self,
        question: str,
        **kwargs,
    ) -> Any:
        """Execute query with full tracing."""
        pipeline_type = getattr(
            self._pipeline, 'pipeline_type',
            type(self._pipeline).__name__
        )

        trace_id = self._tracer.start_trace(
            query=question,
            pipeline_type=str(pipeline_type),
        )

        try:
            # Track overall query
            step = self._tracer.start_step(
                TraceStepType.ANSWER_GENERATION,
                "Full Query Execution",
                {"question": question, **kwargs},
            )

            result = await self._pipeline.query(question, **kwargs)

            self._tracer.complete_step(
                step,
                {"success": getattr(result, 'success', True)},
            )

            confidence = getattr(result, 'metrics', {}).get('confidence_score', 0.5)
            answer = getattr(result, 'answer', str(result))

            self._tracer.complete_trace(
                answer=answer,
                confidence=confidence,
                trace_id=trace_id,
            )

            return result

        except Exception as e:
            self._tracer.fail_trace(str(e), trace_id=trace_id)
            raise


# Singleton instance
_query_tracer: Optional[QueryTracer] = None


def get_query_tracer() -> QueryTracer:
    """Get the query tracer singleton."""
    global _query_tracer
    if _query_tracer is None:
        _query_tracer = QueryTracer()
    return _query_tracer

