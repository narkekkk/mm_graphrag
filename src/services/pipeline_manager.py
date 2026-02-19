"""
Pipeline Manager for running and comparing RAG pipelines.

Enables A/B testing between GraphRAG and MMGraphRAG to evaluate:
1. Answer quality
2. Execution time
3. Reasoning depth
4. Cross-modal insights (MMGraphRAG specific)
"""

import asyncio
import time
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

import google.generativeai as genai
from tenacity import retry, stop_after_attempt, wait_exponential
import structlog

from src.core.config import get_settings
from src.services.base_rag import (
    BaseRAGPipeline,
    PipelineType,
    QueryResult,
    PipelineComparison,
)
from src.services.graph_rag_adapter import GraphRAGAdapter, get_graph_rag_adapter
from src.services.mm_graph_rag import MMGraphRAGService, get_mm_graph_rag_service
from src.models.asset import ExtractedAssets

settings = get_settings()
logger = structlog.get_logger()

# Configure Gemini for comparison analysis
genai.configure(api_key=settings.google_api_key)


ANSWER_COMPARISON_PROMPT = """Compare these two answers from different RAG pipelines for the same question.

## Question:
{question}

## GraphRAG Answer:
{graph_rag_answer}

## MMGraphRAG Answer (Multimodal):
{mm_graph_rag_answer}

Analyze and return JSON:
{{
  "answer_similarity": 0.0-1.0,  // Semantic similarity of core information
  "graph_rag_unique_insights": ["insight1", "insight2"],  // Insights only in GraphRAG
  "mm_graph_rag_unique_insights": ["insight1", "insight2"],  // Insights only in MMGraphRAG
  "visual_context_contribution": "description of how visual context improved the answer",
  "recommended_pipeline": "graph_rag|mm_graph_rag|both",
  "reasoning": "explanation of recommendation"
}}

Return ONLY valid JSON."""


class PipelineManager:
    """
    Manager for multiple RAG pipelines with comparison capabilities.
    
    Provides:
    - Unified interface to run queries on different pipelines
    - A/B comparison of results
    - Metrics aggregation
    - Pipeline selection based on query type
    """
    
    def __init__(self):
        self._pipelines: Dict[PipelineType, BaseRAGPipeline] = {}
        self._comparison_model = genai.GenerativeModel(settings.normalizer_model)
        self._metrics_history: List[Dict] = []
    
    def _get_pipeline(self, pipeline_type: PipelineType) -> BaseRAGPipeline:
        """Get or initialize a pipeline."""
        if pipeline_type not in self._pipelines:
            if pipeline_type == PipelineType.GRAPH_RAG:
                self._pipelines[pipeline_type] = get_graph_rag_adapter()
            elif pipeline_type == PipelineType.MM_GRAPH_RAG:
                self._pipelines[pipeline_type] = get_mm_graph_rag_service()
            else:
                raise ValueError(f"Unknown pipeline type: {pipeline_type}")
        
        return self._pipelines[pipeline_type]
    
    async def query(
        self,
        question: str,
        pipeline_type: PipelineType = PipelineType.GRAPH_RAG,
        return_reasoning: bool = False,
        return_raw_results: bool = False,
        **kwargs,
    ) -> QueryResult:
        """
        Run a query on a specific pipeline.
        
        Args:
            question: Natural language question
            pipeline_type: Which pipeline to use
            return_reasoning: Include reasoning path
            return_raw_results: Include raw query results
            
        Returns:
            QueryResult from the selected pipeline
        """
        pipeline = self._get_pipeline(pipeline_type)
        
        result = await pipeline.query(
            question=question,
            return_reasoning=return_reasoning,
            return_raw_results=return_raw_results,
            **kwargs,
        )
        
        # Store metrics
        if result.metrics:
            self._metrics_history.append(result.metrics)
        
        return result
    
    async def query_all(
        self,
        question: str,
        return_reasoning: bool = False,
        return_raw_results: bool = False,
        **kwargs,
    ) -> Dict[str, QueryResult]:
        """
        Run a query on ALL available pipelines in parallel.
        
        Args:
            question: Natural language question
            
        Returns:
            Dict mapping pipeline type to result
        """
        tasks = []
        pipeline_types = [PipelineType.GRAPH_RAG, PipelineType.MM_GRAPH_RAG]
        
        for ptype in pipeline_types:
            pipeline = self._get_pipeline(ptype)
            task = pipeline.query(
                question=question,
                return_reasoning=return_reasoning,
                return_raw_results=return_raw_results,
                **kwargs,
            )
            tasks.append((ptype, task))
        
        results = {}
        for ptype, task in tasks:
            try:
                result = await task
                results[ptype.value] = result
                
                if result.metrics:
                    self._metrics_history.append(result.metrics)
            except Exception as e:
                logger.error(f"Pipeline {ptype} failed: {e}")
                results[ptype.value] = QueryResult(
                    answer=f"Pipeline error: {str(e)}",
                    success=False,
                    pipeline_type=ptype.value,
                )
        
        return results
    
    async def compare_pipelines(
        self,
        question: str,
        return_reasoning: bool = True,
        return_raw_results: bool = False,
        analyze_differences: bool = True,
        **kwargs,
    ) -> PipelineComparison:
        """
        Run query on both pipelines and compare results.
        
        This is the main A/B testing method for pipeline comparison.
        
        Args:
            question: Natural language question
            return_reasoning: Include reasoning paths
            return_raw_results: Include raw results
            analyze_differences: Use LLM to analyze answer differences
            
        Returns:
            PipelineComparison with both results and analysis
        """
        logger.info(f"Comparing pipelines for: {question}")
        
        # Run both pipelines in parallel
        graph_rag_task = self.query(
            question=question,
            pipeline_type=PipelineType.GRAPH_RAG,
            return_reasoning=return_reasoning,
            return_raw_results=return_raw_results,
            **kwargs,
        )
        
        mm_graph_rag_task = self.query(
            question=question,
            pipeline_type=PipelineType.MM_GRAPH_RAG,
            return_reasoning=return_reasoning,
            return_raw_results=return_raw_results,
            **kwargs,
        )
        
        # Wait for both results
        graph_rag_result, mm_graph_rag_result = await asyncio.gather(
            graph_rag_task,
            mm_graph_rag_task,
            return_exceptions=True,
        )
        
        # Handle exceptions
        if isinstance(graph_rag_result, Exception):
            logger.error(f"GraphRAG failed: {graph_rag_result}")
            graph_rag_result = QueryResult(
                answer=f"Error: {str(graph_rag_result)}",
                success=False,
                pipeline_type=PipelineType.GRAPH_RAG.value,
            )
        
        if isinstance(mm_graph_rag_result, Exception):
            logger.error(f"MMGraphRAG failed: {mm_graph_rag_result}")
            mm_graph_rag_result = QueryResult(
                answer=f"Error: {str(mm_graph_rag_result)}",
                success=False,
                pipeline_type=PipelineType.MM_GRAPH_RAG.value,
            )
        
        # Calculate execution time difference
        graph_time = graph_rag_result.metrics.get("execution_time_ms", 0) if graph_rag_result.metrics else 0
        mm_time = mm_graph_rag_result.metrics.get("execution_time_ms", 0) if mm_graph_rag_result.metrics else 0
        time_diff = mm_time - graph_time
        
        # Create comparison result
        comparison = PipelineComparison(
            query=question,
            graph_rag_result=graph_rag_result,
            mm_graph_rag_result=mm_graph_rag_result,
            execution_time_diff_ms=time_diff,
        )
        
        # Analyze differences using LLM if requested
        if analyze_differences and graph_rag_result.success and mm_graph_rag_result.success:
            analysis = await self._analyze_answer_differences(
                question=question,
                graph_rag_answer=graph_rag_result.answer,
                mm_graph_rag_answer=mm_graph_rag_result.answer,
            )
            
            comparison.answer_similarity = analysis.get("answer_similarity", 0.0)
            comparison.graph_rag_unique_insights = analysis.get("graph_rag_unique_insights", [])
            comparison.mm_graph_rag_unique_insights = analysis.get("mm_graph_rag_unique_insights", [])
            comparison.visual_context_contribution = analysis.get("visual_context_contribution")
        
        return comparison
    
    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=2, max=15),
    )
    async def _analyze_answer_differences(
        self,
        question: str,
        graph_rag_answer: str,
        mm_graph_rag_answer: str,
    ) -> Dict[str, Any]:
        """Use LLM to analyze differences between answers."""
        prompt = ANSWER_COMPARISON_PROMPT.format(
            question=question,
            graph_rag_answer=graph_rag_answer,
            mm_graph_rag_answer=mm_graph_rag_answer,
        )
        
        try:
            response = self._comparison_model.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
            )
            
            import json
            return json.loads(response.text.strip())
            
        except Exception as e:
            logger.error(f"Failed to analyze differences: {e}")
            return {
                "answer_similarity": 0.0,
                "graph_rag_unique_insights": [],
                "mm_graph_rag_unique_insights": [],
                "visual_context_contribution": None,
            }
    
    async def build_knowledge_graph(
        self,
        creative_id: str,
        extracted_assets: ExtractedAssets,
        visual_data: Optional[bytes] = None,
        pipeline_type: Optional[PipelineType] = None,
        build_both: bool = True,
        **kwargs,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Build knowledge graph using specified or all pipelines.
        
        Args:
            creative_id: ID of the creative
            extracted_assets: Assets extracted from creative
            visual_data: Raw visual data (required for MMGraphRAG)
            pipeline_type: Specific pipeline to use, or None for both
            build_both: If True and no pipeline specified, build with both
            
        Returns:
            Dict mapping pipeline type to build stats
        """
        results = {}
        
        if pipeline_type:
            # Build with specific pipeline
            pipeline = self._get_pipeline(pipeline_type)
            stats = await pipeline.build_knowledge_graph(
                creative_id=creative_id,
                extracted_assets=extracted_assets,
                visual_data=visual_data,
                **kwargs,
            )
            results[pipeline_type.value] = stats
        
        elif build_both:
            # Build with both pipelines
            for ptype in [PipelineType.GRAPH_RAG, PipelineType.MM_GRAPH_RAG]:
                try:
                    pipeline = self._get_pipeline(ptype)
                    stats = await pipeline.build_knowledge_graph(
                        creative_id=creative_id,
                        extracted_assets=extracted_assets,
                        visual_data=visual_data,
                        **kwargs,
                    )
                    results[ptype.value] = stats
                except Exception as e:
                    logger.error(f"Failed to build with {ptype}: {e}")
                    results[ptype.value] = {"error": str(e)}
        
        return results

    async def build_paper_mmkg(
        self,
        creative_id: str,
        extracted_assets: ExtractedAssets,
        visual_data: Optional[bytes] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Build canonical paper-style MMKG.

        This is the primary ingestion path for `ingestion_pipeline_mode=paper`
        and can be used in `dual` mode alongside legacy GraphRAG graph building.
        """
        pipeline = self._get_pipeline(PipelineType.MM_GRAPH_RAG)

        build_fn = getattr(pipeline, "build_paper_mmkg", None)
        if callable(build_fn):
            return await build_fn(
                creative_id=creative_id,
                extracted_assets=extracted_assets,
                visual_data=visual_data,
                **kwargs,
            )

        # Backward-compatible fallback while rolling out
        return await pipeline.build_knowledge_graph(
            creative_id=creative_id,
            extracted_assets=extracted_assets,
            visual_data=visual_data,
            **kwargs,
        )
    
    def get_metrics_summary(self) -> Dict[str, Any]:
        """Get aggregated metrics from all pipeline runs."""
        if not self._metrics_history:
            return {"message": "No metrics collected yet"}
        
        # Group by pipeline
        by_pipeline = {}
        for m in self._metrics_history:
            ptype = m.get("pipeline_type", "unknown")
            if ptype not in by_pipeline:
                by_pipeline[ptype] = []
            by_pipeline[ptype].append(m)
        
        # Calculate stats per pipeline
        summary = {}
        for ptype, metrics_list in by_pipeline.items():
            times = [m.get("execution_time_ms", 0) for m in metrics_list]
            summary[ptype] = {
                "total_queries": len(metrics_list),
                "avg_execution_time_ms": sum(times) / len(times) if times else 0,
                "min_execution_time_ms": min(times) if times else 0,
                "max_execution_time_ms": max(times) if times else 0,
                "modalities_used": list(set(
                    mod
                    for m in metrics_list
                    for mod in m.get("modalities_used", [])
                )),
            }
        
        return summary
    
    def clear_metrics(self) -> None:
        """Clear metrics history."""
        self._metrics_history = []


# Singleton instance
_pipeline_manager: Optional[PipelineManager] = None


def get_pipeline_manager() -> PipelineManager:
    """Get the pipeline manager singleton."""
    global _pipeline_manager
    if _pipeline_manager is None:
        _pipeline_manager = PipelineManager()
    return _pipeline_manager
