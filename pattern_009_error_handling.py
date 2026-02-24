#!/usr/bin/env python3
"""
Pattern 009: Error Handling & Retry Strategies

This script demonstrates comprehensive error handling and retry strategies for
robust entity extraction workflows. It showcases:

- Retry with exponential backoff: Automatic retry with increasing delays for
transient failures using tenacity
- Circuit breaker pattern: Prevent cascade failures by stopping requests to
failing services temporarily
- Dead letter queue: Capture and store failed extractions for later analysis
and reprocessing
- Error categorization: Distinguish between validation, API, network, and
system errors for appropriate handling
- Partial extraction handling: Recover and use partial results when full
extraction fails
- Logging/observability: Comprehensive metrics and logging for monitoring
extraction health

Usage:
    python3 pattern_009_error_handling.py

Output:
    Demonstrates error handling patterns with simulated failure scenarios
"""

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, auto
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple, Union
from collections import deque

import langextract as lx

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# =============================================================================
# Error Categorization
# =============================================================================

class ErrorCategory(Enum):
    """Categories of extraction errors for targeted handling."""
    VALIDATION = auto()      # Input validation errors (invalid text, bad schema)
    API = auto()             # API-level errors (rate limits, auth, quota)
    NETWORK = auto()         # Network connectivity issues
    TIMEOUT = auto()         # Request timeouts
    SYSTEM = auto()          # System/internal errors
    UNKNOWN = auto()         # Uncategorized errors


class ErrorSeverity(Enum):
    """Severity levels for errors."""
    LOW = "low"              # Minor issue, can continue
    MEDIUM = "medium"        # Notable issue, monitor closely
    HIGH = "high"            # Serious issue, may need intervention
    CRITICAL = "critical"    # System failure, stop processing


@dataclass
class ExtractionError:
    """Structured error information for extraction failures."""
    category: ErrorCategory
    severity: ErrorSeverity
    message: str
    original_error: Optional[Exception] = None
    context: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.utcnow)
    retryable: bool = True
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert error to dictionary for serialization."""
        return {
            "category": self.category.name,
            "severity": self.severity.value,
            "message": self.message,
            "timestamp": self.timestamp.isoformat(),
            "retryable": self.retryable,
            "context": self.context,
            "error_type": type(self.original_error).__name__ if self.original_error else None,
        }


def categorize_error(error: Exception, context: Dict[str, Any] = None) -> ExtractionError:
    """
    Categorize an exception into an ExtractionError.
    
    Args:
        error: The original exception
        context: Additional context about the error
        
    Returns:
        Categorized ExtractionError
    """
    context = context or {}
    error_str = str(error).lower()
    error_type = type(error).__name__
    
    # Validation errors
    if any(kw in error_str for kw in ['invalid', 'validation', 'schema', 'parse', 'format']):
        return ExtractionError(
            category=ErrorCategory.VALIDATION,
            severity=ErrorSeverity.MEDIUM,
            message=str(error),
            original_error=error,
            context=context,
            retryable=False  # Validation errors won't fix on retry
        )
    
    # API errors
    if any(kw in error_str for kw in ['rate limit', 'quota', 'unauthorized', 'forbidden', 'api']):
        severity = ErrorSeverity.HIGH if 'rate limit' in error_str else ErrorSeverity.MEDIUM
        return ExtractionError(
            category=ErrorCategory.API,
            severity=severity,
            message=str(error),
            original_error=error,
            context=context,
            retryable=True
        )
    
    # Network errors
    if any(kw in error_str for kw in ['connection', 'network', 'dns', 'unreachable', 'refused']):
        return ExtractionError(
            category=ErrorCategory.NETWORK,
            severity=ErrorSeverity.MEDIUM,
            message=str(error),
            original_error=error,
            context=context,
            retryable=True
        )
    
    # Timeout errors
    if any(kw in error_str for kw in ['timeout', 'timed out']):
        return ExtractionError(
            category=ErrorCategory.TIMEOUT,
            severity=ErrorSeverity.HIGH,
            message=str(error),
            original_error=error,
            context=context,
            retryable=True
        )
    
    # System errors
    if any(kw in error_str for kw in ['memory', 'disk', 'resource', 'internal']):
        return ExtractionError(
            category=ErrorCategory.SYSTEM,
            severity=ErrorSeverity.CRITICAL,
            message=str(error),
            original_error=error,
            context=context,
            retryable=False
        )
    
    # Unknown errors - assume retryable
    return ExtractionError(
        category=ErrorCategory.UNKNOWN,
        severity=ErrorSeverity.MEDIUM,
        message=str(error),
        original_error=error,
        context=context,
        retryable=True
    )


# =============================================================================
# Circuit Breaker Pattern
# =============================================================================

class CircuitState(Enum):
    """States for the circuit breaker."""
    CLOSED = "closed"        # Normal operation, requests pass through
    OPEN = "open"            # Failure threshold reached, reject requests
    HALF_OPEN = "half_open"  # Testing if service has recovered


@dataclass
class CircuitBreakerConfig:
    """Configuration for circuit breaker."""
    failure_threshold: int = 5           # Failures before opening circuit
    recovery_timeout_sec: float = 30.0   # Time before attempting recovery
    half_open_max_calls: int = 3         # Test calls in half-open state
    success_threshold: int = 2           # Successes needed to close circuit


class CircuitBreaker:
    """
    Circuit breaker pattern implementation for extraction services.
    
    Prevents cascade failures by stopping requests to a failing service
    and periodically testing for recovery.
    
    Usage:
        breaker = CircuitBreaker("gemini-api", CircuitBreakerConfig())
        
        with breaker:
            result = lx.extract(...)
    """
    
    def __init__(self, name: str, config: CircuitBreakerConfig = None):
        self.name = name
        self.config = config or CircuitBreakerConfig()
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.success_count = 0
        self.last_failure_time: Optional[float] = None
        self.half_open_calls = 0
        self._lock = asyncio.Lock()
        
    async def call(self, func: Callable, *args, **kwargs) -> Any:
        """
        Execute a function with circuit breaker protection.
        
        Args:
            func: Function to execute
            *args, **kwargs: Arguments to pass to function
            
        Returns:
            Function result
            
        Raises:
            CircuitBreakerOpen: If circuit is open
            Exception: If function execution fails
        """
        async with self._lock:
            await self._update_state()
            
            if self.state == CircuitState.OPEN:
                raise CircuitBreakerOpen(f"Circuit '{self.name}' is OPEN")
            
            if self.state == CircuitState.HALF_OPEN:
                if self.half_open_calls >= self.config.half_open_max_calls:
                    raise CircuitBreakerOpen(f"Circuit '{self.name}' half-open limit reached")
                self.half_open_calls += 1
        
        # Execute outside lock
        try:
            result = await func(*args, **kwargs) if asyncio.iscoroutinefunction(func) else func(*args, **kwargs)
            await self._on_success()
            return result
        except Exception as e:
            await self._on_failure()
            raise e
    
    async def _update_state(self):
        """Update circuit state based on time and thresholds."""
        if self.state == CircuitState.OPEN:
            if self.last_failure_time and \
               (time.time() - self.last_failure_time) >= self.config.recovery_timeout_sec:
                logger.info(f"Circuit '{self.name}': OPEN -> HALF_OPEN")
                self.state = CircuitState.HALF_OPEN
                self.half_open_calls = 0
                self.success_count = 0
    
    async def _on_success(self):
        """Handle successful call."""
        async with self._lock:
            if self.state == CircuitState.HALF_OPEN:
                self.success_count += 1
                if self.success_count >= self.config.success_threshold:
                    logger.info(f"Circuit '{self.name}': HALF_OPEN -> CLOSED")
                    self._reset()
            else:
                # In CLOSED state, just reset failure count on success
                if self.failure_count > 0:
                    self.failure_count = 0
    
    async def _on_failure(self):
        """Handle failed call."""
        async with self._lock:
            self.failure_count += 1
            self.last_failure_time = time.time()
            
            if self.state == CircuitState.HALF_OPEN:
                logger.warning(f"Circuit '{self.name}': HALF_OPEN -> OPEN")
                self.state = CircuitState.OPEN
            elif self.failure_count >= self.config.failure_threshold:
                logger.error(f"Circuit '{self.name}': CLOSED -> OPEN (failures: {self.failure_count})")
                self.state = CircuitState.OPEN
    
    def _reset(self):
        """Reset circuit to closed state."""
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.success_count = 0
        self.half_open_calls = 0
        self.last_failure_time = None
    
    def get_state(self) -> Dict[str, Any]:
        """Get current circuit state for monitoring."""
        return {
            "name": self.name,
            "state": self.state.value,
            "failure_count": self.failure_count,
            "success_count": self.success_count,
            "last_failure_time": self.last_failure_time,
        }


class CircuitBreakerOpen(Exception):
    """Exception raised when circuit breaker is open."""
    pass


# =============================================================================
# Dead Letter Queue
# =============================================================================

@dataclass
class FailedExtraction:
    """Record of a failed extraction for dead letter queue."""
    id: str
    text: str
    prompt_description: str
    examples: List[Any]
    error: ExtractionError
    timestamp: datetime
    retry_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "id": self.id,
            "text": self.text[:500] + "..." if len(self.text) > 500 else self.text,
            "error": self.error.to_dict(),
            "timestamp": self.timestamp.isoformat(),
            "retry_count": self.retry_count,
            "metadata": self.metadata,
        }


class DeadLetterQueue:
    """
    Queue for storing failed extractions for later analysis and reprocessing.
    
    Features:
    - Persistent storage of failed extractions
    - Configurable max size with eviction policies
    - Retry functionality for failed items
    - Export for offline analysis
    """
    
    def __init__(self, max_size: int = 10000, persistence_path: Optional[str] = None):
        self.max_size = max_size
        self.persistence_path = persistence_path
        self._queue: deque = deque(maxlen=max_size)
        self._stats = {
            "total_failed": 0,
            "total_retried": 0,
            "total_successful_retries": 0,
        }
        
    def enqueue(self, failed: FailedExtraction) -> bool:
        """
        Add a failed extraction to the queue.
        
        Args:
            failed: Failed extraction record
            
        Returns:
            True if added successfully, False if queue is full
        """
        if len(self._queue) >= self.max_size:
            logger.warning("Dead letter queue is full, dropping oldest item")
            self._queue.popleft()
        
        self._queue.append(failed)
        self._stats["total_failed"] += 1
        
        logger.info(f"Added failed extraction {failed.id} to DLQ "
                   f"(category: {failed.error.category.name})")
        
        if self.persistence_path:
            self._persist()
        
        return True
    
    def dequeue(self) -> Optional[FailedExtraction]:
        """Remove and return the oldest failed extraction."""
        if self._queue:
            return self._queue.popleft()
        return None
    
    def peek(self, n: int = 10) -> List[FailedExtraction]:
        """View up to n items without removing them."""
        return list(self._queue)[:n]
    
    def get_by_category(self, category: ErrorCategory) -> List[FailedExtraction]:
        """Get all failed extractions of a specific error category."""
        return [f for f in self._queue if f.error.category == category]
    
    def get_retryable(self, max_retries: int = 3) -> List[FailedExtraction]:
        """Get items that can be retried (retryable errors, under max retries)."""
        return [
            f for f in self._queue 
            if f.error.retryable and f.retry_count < max_retries
        ]
    
    def clear(self):
        """Clear all items from the queue."""
        self._queue.clear()
        logger.info("Dead letter queue cleared")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get queue statistics."""
        stats = self._stats.copy()
        stats["current_size"] = len(self._queue)
        stats["max_size"] = self.max_size
        
        # Count by category
        category_counts = {}
        for f in self._queue:
            cat = f.error.category.name
            category_counts[cat] = category_counts.get(cat, 0) + 1
        stats["by_category"] = category_counts
        
        return stats
    
    def export_to_file(self, path: str):
        """Export all items to a JSONL file for analysis."""
        with open(path, 'w') as f:
            for item in self._queue:
                f.write(json.dumps(item.to_dict()) + '\n')
        logger.info(f"Exported {len(self._queue)} items to {path}")
    
    def _persist(self):
        """Persist queue to disk if path is configured."""
        if self.persistence_path:
            self.export_to_file(self.persistence_path)


# =============================================================================
# Retry with Exponential Backoff
# =============================================================================

@dataclass
class RetryConfig:
    """Configuration for retry behavior."""
    max_attempts: int = 3
    base_delay_sec: float = 1.0
    max_delay_sec: float = 60.0
    exponential_base: float = 2.0
    jitter: bool = True  # Add randomness to prevent thundering herd
    retryable_categories: List[ErrorCategory] = field(default_factory=lambda: [
        ErrorCategory.API, ErrorCategory.NETWORK, ErrorCategory.TIMEOUT
    ])


class RetryHandler:
    """
    Handles retries with exponential backoff for extraction operations.
    
    Features:
    - Configurable max attempts and delays
    - Jitter to prevent thundering herd
    - Category-based retry decisions
    - Detailed logging of retry attempts
    """
    
    def __init__(self, config: RetryConfig = None):
        self.config = config or RetryConfig()
        
    async def execute_with_retry(
        self,
        func: Callable,
        *args,
        on_retry: Optional[Callable[[int, Exception], None]] = None,
        **kwargs
    ) -> Tuple[Any, int]:
        """
        Execute a function with retry logic.
        
        Args:
            func: Function to execute
            *args, **kwargs: Arguments to pass to function
            on_retry: Optional callback called on each retry (attempt_num, error)
            
        Returns:
            Tuple of (result, attempts_made)
            
        Raises:
            Exception: If all retries are exhausted
        """
        last_error = None
        
        for attempt in range(1, self.config.max_attempts + 1):
            try:
                if asyncio.iscoroutinefunction(func):
                    result = await func(*args, **kwargs)
                else:
                    result = func(*args, **kwargs)
                
                if attempt > 1:
                    logger.info(f"Function succeeded on attempt {attempt}")
                
                return result, attempt
                
            except Exception as e:
                last_error = e
                categorized = categorize_error(e)
                
                # Don't retry non-retryable categories
                if categorized.category not in self.config.retryable_categories:
                    logger.warning(f"Non-retryable error: {categorized.category.name}")
                    raise
                
                if attempt < self.config.max_attempts:
                    delay = self._calculate_delay(attempt)
                    logger.warning(
                        f"Attempt {attempt} failed: {e}. "
                        f"Retrying in {delay:.2f}s..."
                    )
                    
                    if on_retry:
                        on_retry(attempt, e)
                    
                    await asyncio.sleep(delay)
                else:
                    logger.error(f"All {self.config.max_attempts} attempts failed")
        
        raise last_error
    
    def _calculate_delay(self, attempt: int) -> float:
        """Calculate delay with exponential backoff and optional jitter."""
        delay = self.config.base_delay_sec * (self.config.exponential_base ** (attempt - 1))
        delay = min(delay, self.config.max_delay_sec)
        
        if self.config.jitter:
            import random
            # Add +/- 25% jitter
            delay = delay * (0.75 + random.random() * 0.5)
        
        return delay


# =============================================================================
# Partial Extraction Handler
# =============================================================================

@dataclass
class PartialExtractionResult:
    """Result containing both successful and failed extractions."""
    successful: List[Any]
    failed: List[Dict[str, Any]]
    partial_data: Optional[Any] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class PartialExtractionHandler:
    """
    Handles partial extraction results when full extraction fails.
    
    Strategies:
    - Extract from smaller chunks
    - Use fallback models
    - Return partial results with error context
    """
    
    def __init__(
        self,
        chunk_size: int = 500,
        fallback_model: Optional[str] = None
    ):
        self.chunk_size = chunk_size
        self.fallback_model = fallback_model
        
    async def extract_with_fallback(
        self,
        text: str,
        prompt: str,
        examples: List[Any],
        primary_extract_func: Callable,
        fallback_extract_func: Optional[Callable] = None
    ) -> PartialExtractionResult:
        """
        Attempt extraction with fallback strategies.
        
        Args:
            text: Text to extract from
            prompt: Extraction prompt
            examples: Example extractions
            primary_extract_func: Primary extraction function
            fallback_extract_func: Optional fallback function
            
        Returns:
            PartialExtractionResult with successful and failed extractions
        """
        successful = []
        failed = []
        
        # Try primary extraction
        try:
            result = await primary_extract_func(text, prompt, examples)
            return PartialExtractionResult(
                successful=result.extractions if result else [],
                failed=[],
                metadata={"strategy": "primary", "chunks": 1}
            )
        except Exception as primary_error:
            logger.warning(f"Primary extraction failed: {primary_error}")
            
            # Try fallback if available
            if fallback_extract_func:
                try:
                    result = await fallback_extract_func(text, prompt, examples)
                    return PartialExtractionResult(
                        successful=result.extractions if result else [],
                        failed=[],
                        metadata={"strategy": "fallback", "chunks": 1}
                    )
                except Exception as fallback_error:
                    logger.warning(f"Fallback extraction failed: {fallback_error}")
            
            # Try chunking
            return await self._extract_by_chunks(
                text, prompt, examples, primary_extract_func
            )
    
    async def _extract_by_chunks(
        self,
        text: str,
        prompt: str,
        examples: List[Any],
        extract_func: Callable
    ) -> PartialExtractionResult:
        """Extract from smaller chunks to isolate failures."""
        chunks = self._split_text(text, self.chunk_size)
        successful = []
        failed = []
        
        logger.info(f"Attempting chunked extraction with {len(chunks)} chunks")
        
        for i, chunk in enumerate(chunks):
            try:
                result = await extract_func(chunk, prompt, examples)
                if result and result.extractions:
                    successful.extend(result.extractions)
            except Exception as e:
                logger.warning(f"Chunk {i} failed: {e}")
                failed.append({
                    "chunk_index": i,
                    "chunk_text": chunk[:200] + "..." if len(chunk) > 200 else chunk,
                    "error": str(e)
                })
        
        return PartialExtractionResult(
            successful=successful,
            failed=failed,
            metadata={
                "strategy": "chunked",
                "total_chunks": len(chunks),
                "successful_chunks": len(chunks) - len(failed)
            }
        )
    
    def _split_text(self, text: str, chunk_size: int) -> List[str]:
        """Split text into chunks at sentence boundaries when possible."""
        if len(text) <= chunk_size:
            return [text]
        
        chunks = []
        current_chunk = ""
        
        # Simple sentence splitting
        sentences = text.replace('! ', '!|').replace('? ', '?|').replace('. ', '.|').split('|')
        
        for sentence in sentences:
            if len(current_chunk) + len(sentence) <= chunk_size:
                current_chunk += sentence + " "
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence + " "
        
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        return chunks if chunks else [text]  # Fallback to full text


# =============================================================================
# Observability & Metrics
# =============================================================================

@dataclass
class ExtractionMetrics:
    """Metrics for extraction operations."""
    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    retried_requests: int = 0
    circuit_breaker_opens: int = 0
    total_latency_ms: float = 0.0
    errors_by_category: Dict[str, int] = field(default_factory=dict)
    start_time: Optional[float] = None
    
    @property
    def success_rate(self) -> float:
        """Calculate success rate as percentage."""
        if self.total_requests == 0:
            return 0.0
        return (self.successful_requests / self.total_requests) * 100
    
    @property
    def average_latency_ms(self) -> float:
        """Calculate average latency."""
        if self.successful_requests == 0:
            return 0.0
        return self.total_latency_ms / self.successful_requests
    
    def record_success(self, latency_ms: float):
        """Record a successful extraction."""
        self.total_requests += 1
        self.successful_requests += 1
        self.total_latency_ms += latency_ms
    
    def record_failure(self, category: ErrorCategory):
        """Record a failed extraction."""
        self.total_requests += 1
        self.failed_requests += 1
        cat_name = category.name
        self.errors_by_category[cat_name] = self.errors_by_category.get(cat_name, 0) + 1
    
    def record_retry(self):
        """Record a retry attempt."""
        self.retried_requests += 1
    
    def record_circuit_breaker_open(self):
        """Record circuit breaker opening."""
        self.circuit_breaker_opens += 1
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert metrics to dictionary."""
        return {
            "total_requests": self.total_requests,
            "successful_requests": self.successful_requests,
            "failed_requests": self.failed_requests,
            "success_rate_percent": round(self.success_rate, 2),
            "retried_requests": self.retried_requests,
            "circuit_breaker_opens": self.circuit_breaker_opens,
            "average_latency_ms": round(self.average_latency_ms, 2),
            "errors_by_category": self.errors_by_category,
        }


class MetricsCollector:
    """Collects and reports metrics for extraction operations."""
    
    def __init__(self):
        self.metrics = ExtractionMetrics()
        self._histograms: Dict[str, List[float]] = {}
        
    def record_extraction(
        self,
        success: bool,
        latency_ms: float,
        error_category: Optional[ErrorCategory] = None
    ):
        """Record an extraction attempt."""
        if success:
            self.metrics.record_success(latency_ms)
        else:
            self.metrics.record_failure(error_category or ErrorCategory.UNKNOWN)
    
    def record_latency_bucket(self, bucket_name: str, latency_ms: float):
        """Record latency in a named histogram bucket."""
        if bucket_name not in self._histograms:
            self._histograms[bucket_name] = []
        self._histograms[bucket_name].append(latency_ms)
    
    def get_percentile(self, bucket_name: str, percentile: float) -> float:
        """Get percentile latency for a bucket."""
        if bucket_name not in self._histograms or not self._histograms[bucket_name]:
            return 0.0
        
        sorted_latencies = sorted(self._histograms[bucket_name])
        index = int(len(sorted_latencies) * percentile / 100)
        return sorted_latencies[min(index, len(sorted_latencies) - 1)]
    
    def print_report(self):
        """Print a formatted metrics report."""
        print("\n" + "=" * 70)
        print("Extraction Metrics Report")
        print("=" * 70)
        
        metrics = self.metrics.to_dict()
        print(f"\nTotal Requests:     {metrics['total_requests']}")
        print(f"Successful:         {metrics['successful_requests']}")
        print(f"Failed:             {metrics['failed_requests']}")
        print(f"Success Rate:       {metrics['success_rate_percent']}%")
        print(f"Retried Requests:   {metrics['retried_requests']}")
        print(f"Circuit Break Opens:{metrics['circuit_breaker_opens']}")
        print(f"Avg Latency:        {metrics['average_latency_ms']}ms")
        
        if metrics['errors_by_category']:
            print("\nErrors by Category:")
            for cat, count in metrics['errors_by_category'].items():
                print(f"  - {cat}: {count}")
        
        if self._histograms:
            print("\nLatency Percentiles:")
            for bucket in self._histograms:
                p50 = self.get_percentile(bucket, 50)
                p95 = self.get_percentile(bucket, 95)
                p99 = self.get_percentile(bucket, 99)
                print(f"  {bucket}: p50={p50:.1f}ms, p95={p95:.1f}ms, p99={p99:.1f}ms")
        
        print("=" * 70)


# =============================================================================
# Resilient Extractor - Putting It All Together
# =============================================================================

class ResilientExtractor:
    """
    High-level extractor with comprehensive error handling.
    
    Combines:
    - Retry with exponential backoff
    - Circuit breaker pattern
    - Dead letter queue
    - Error categorization
    - Partial extraction handling
    - Metrics collection
    """
    
    def __init__(
        self,
        prompt_description: str,
        examples: List[Any],
        retry_config: Optional[RetryConfig] = None,
        circuit_config: Optional[CircuitBreakerConfig] = None,
        dlq: Optional[DeadLetterQueue] = None,
        metrics: Optional[MetricsCollector] = None,
        model_id: str = "gemini-2.5-flash",
        enable_partial: bool = True
    ):
        self.prompt = prompt_description
        self.examples = examples
        self.model_id = model_id
        self.enable_partial = enable_partial
        
        self.retry_handler = RetryHandler(retry_config or RetryConfig())
        self.circuit_breaker = CircuitBreaker("extraction-api", circuit_config)
        self.dlq = dlq or DeadLetterQueue()
        self.metrics = metrics or MetricsCollector()
        self.partial_handler = PartialExtractionHandler() if enable_partial else None
        
    async def extract(self, text: str, metadata: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Perform extraction with full error handling.
        
        Args:
            text: Text to extract from
            metadata: Optional metadata for logging
            
        Returns:
            Dictionary with extraction results and status
        """
        start_time = time.time()
        metadata = metadata or {}
        extraction_id = metadata.get("id", f"ext_{int(start_time * 1000)}")
        
        try:
            # Check circuit breaker
            result = await self.circuit_breaker.call(
                self._extract_with_retry,
                text,
                extraction_id
            )
            
            latency_ms = (time.time() - start_time) * 1000
            self.metrics.record_extraction(success=True, latency_ms=latency_ms)
            
            return {
                "success": True,
                "extraction_id": extraction_id,
                "extractions": result.extractions if result else [],
                "latency_ms": latency_ms,
                "from_dlq": False,
            }
            
        except CircuitBreakerOpen:
            self.metrics.metrics.record_circuit_breaker_open()
            return await self._handle_failure(
                extraction_id, text,
                ExtractionError(
                    category=ErrorCategory.API,
                    severity=ErrorSeverity.HIGH,
                    message="Circuit breaker is open",
                    retryable=True
                ),
                metadata
            )
            
        except Exception as e:
            latency_ms = (time.time() - start_time) * 1000
            categorized = categorize_error(e)
            self.metrics.record_extraction(
                success=False,
                latency_ms=latency_ms,
                error_category=categorized.category
            )
            
            return await self._handle_failure(extraction_id, text, categorized, metadata)
    
    async def _extract_with_retry(self, text: str, extraction_id: str):
        """Internal extraction with retry logic."""
        def on_retry(attempt: int, error: Exception):
            self.metrics.record_retry()
            logger.info(f"Retry {attempt} for extraction {extraction_id}")
        
        async def do_extract():
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(
                None,
                lambda: lx.extract(
                    text_or_documents=text,
                    prompt_description=self.prompt,
                    examples=self.examples,
                    model_id=self.model_id,
                )
            )
        
        result, attempts = await self.retry_handler.execute_with_retry(
            do_extract, on_retry=on_retry
        )
        
        return result
    
    async def _handle_failure(
        self,
        extraction_id: str,
        text: str,
        error: ExtractionError,
        metadata: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Handle extraction failure with DLQ and partial extraction."""
        
        # Try partial extraction if enabled
        partial_result = None
        if self.partial_handler and error.retryable:
            partial_result = await self.partial_handler.extract_with_fallback(
                text, self.prompt, self.examples,
                self._extract_with_retry,
                None  # No fallback for simplicity
            )
        
        # Add to dead letter queue
        failed_record = FailedExtraction(
            id=extraction_id,
            text=text,
            prompt_description=self.prompt,
            examples=self.examples,
            error=error,
            timestamp=datetime.utcnow(),
            metadata=metadata
        )
        self.dlq.enqueue(failed_record)
        
        return {
            "success": False,
            "extraction_id": extraction_id,
            "error": error.to_dict(),
            "partial_extractions": partial_result.successful if partial_result else [],
            "partial_metadata": partial_result.metadata if partial_result else {},
            "from_dlq": False,
        }
    
    async def retry_from_dlq(self, max_items: int = 10) -> Dict[str, Any]:
        """Retry failed extractions from the dead letter queue."""
        retryable = self.dlq.get_retryable()[:max_items]
        results = {"successful": 0, "failed": 0, "items": []}
        
        for item in retryable:
            result = await self.extract(item.text, item.metadata)
            
            if result["success"]:
                results["successful"] += 1
                # Remove from DLQ (simplified - in production use proper queue management)
            else:
                results["failed"] += 1
                item.retry_count += 1
            
            results["items"].append({
                "id": item.id,
                "success": result["success"],
                "retry_count": item.retry_count
            })
        
        self.dlq._stats["total_retried"] += len(retryable)
        self.dlq._stats["total_successful_retries"] += results["successful"]
        
        return results
    
    def get_health_status(self) -> Dict[str, Any]:
        """Get overall health status of the extractor."""
        return {
            "circuit_breaker": self.circuit_breaker.get_state(),
            "metrics": self.metrics.metrics.to_dict(),
            "dlq_stats": self.dlq.get_stats(),
            "healthy": (
                self.circuit_breaker.state != CircuitState.OPEN and
                self.metrics.metrics.success_rate > 50
            )
        }


# =============================================================================
# Demo Functions
# =============================================================================

async def demo_retry_with_backoff():
    """Demonstrate retry with exponential backoff."""
    print("\n" + "=" * 70)
    print("Demo 1: Retry with Exponential Backoff")
    print("=" * 70)
    
    retry_config = RetryConfig(
        max_attempts=4,
        base_delay_sec=0.5,
        max_delay_sec=5.0,
        jitter=True
    )
    
    retry_handler = RetryHandler(retry_config)
    
    # Simulate a function that fails first 2 times
    call_count = 0
    
    async def flaky_function():
        nonlocal call_count
        call_count += 1
        if call_count < 3:
            raise ConnectionError(f"Simulated network error (attempt {call_count})")
        return f"Success on attempt {call_count}"
    
    print(f"\nConfig: max_attempts={retry_config.max_attempts}, "
          f"base_delay={retry_config.base_delay_sec}s")
    print("Simulating function that fails first 2 attempts...\n")
    
    start_time = time.time()
    try:
        result, attempts = await retry_handler.execute_with_retry(flaky_function)
        elapsed = time.time() - start_time
        print(f"✓ Result: {result}")
        print(f"✓ Total attempts: {attempts}")
        print(f"✓ Total time: {elapsed:.2f}s")
    except Exception as e:
        print(f"✗ Failed: {e}")
    
    # Show delay calculation
    print("\nDelay calculation (with jitter):")
    for i in range(1, 5):
        delay = retry_handler._calculate_delay(i)
        print(f"  Attempt {i}: ~{delay:.2f}s delay")
    
    print("=" * 70)


async def demo_circuit_breaker():
    """Demonstrate circuit breaker pattern."""
    print("\n" + "=" * 70)
    print("Demo 2: Circuit Breaker Pattern")
    print("=" * 70)
    
    config = CircuitBreakerConfig(
        failure_threshold=3,
        recovery_timeout_sec=2.0,
        half_open_max_calls=2,
        success_threshold=2
    )
    
    breaker = CircuitBreaker("test-service", config)
    
    print(f"\nConfig: failure_threshold={config.failure_threshold}, "
          f"recovery_timeout={config.recovery_timeout_sec}s")
    print(f"\nInitial state: {breaker.state.value}")
    
    # Simulate failures to open circuit
    print("\nSimulating 5 failures...")
    for i in range(5):
        try:
            await breaker.call(lambda: (_ for _ in ()).throw(Exception("Service down")))
        except CircuitBreakerOpen:
            print(f"  Call {i+1}: Circuit breaker OPEN - request rejected")
        except Exception:
            await breaker._on_failure()
            print(f"  Call {i+1}: Failed, state={breaker.state.value}, "
                  f"failures={breaker.failure_count}")
    
    print(f"\nCircuit state after failures: {breaker.state.value}")
    
    # Wait for recovery timeout
    print(f"\nWaiting {config.recovery_timeout_sec}s for recovery timeout...")
    await asyncio.sleep(config.recovery_timeout_sec + 0.1)
    
    # Update state (normally done on next call)
    await breaker._update_state()
    print(f"Circuit state after timeout: {breaker.state.value}")
    
    # Simulate successful recovery
    print("\nSimulating successful recovery calls...")
    for i in range(3):
        try:
            # Simulate success
            await breaker._on_success()
            print(f"  Recovery call {i+1}: Success, state={breaker.state.value}")
        except Exception as e:
            print(f"  Recovery call {i+1}: Failed - {e}")
    
    print(f"\nFinal circuit state: {breaker.state.value}")
    print("=" * 70)


async def demo_dead_letter_queue():
    """Demonstrate dead letter queue functionality."""
    print("\n" + "=" * 70)
    print("Demo 3: Dead Letter Queue")
    print("=" * 70)
    
    dlq = DeadLetterQueue(max_size=100)
    
    # Simulate failed extractions
    print("\nSimulating failed extractions...")
    
    failure_types = [
        (ErrorCategory.NETWORK, "Connection timeout"),
        (ErrorCategory.API, "Rate limit exceeded"),
        (ErrorCategory.VALIDATION, "Invalid input format"),
        (ErrorCategory.NETWORK, "DNS resolution failed"),
        (ErrorCategory.TIMEOUT, "Request timeout after 30s"),
    ]
    
    for i, (category, message) in enumerate(failure_types, 1):
        error = ExtractionError(
            category=category,
            severity=ErrorSeverity.MEDIUM,
            message=message,
            retryable=category in [ErrorCategory.NETWORK, ErrorCategory.API, ErrorCategory.TIMEOUT]
        )
        
        failed = FailedExtraction(
            id=f"ext_{i:03d}",
            text=f"Sample text for extraction {i}",
            prompt_description="Extract entities",
            examples=[],
            error=error,
            timestamp=datetime.utcnow(),
            retry_count=0,
            metadata={"source": f"batch_{i % 3}"}
        )
        
        dlq.enqueue(failed)
        print(f"  Added: {failed.id} - {category.name} ({'retryable' if error.retryable else 'non-retryable'})")
    
    # Show stats
    print(f"\nDLQ Statistics:")
    stats = dlq.get_stats()
    print(f"  Total failed: {stats['total_failed']}")
    print(f"  Current size: {stats['current_size']}")
    print(f"  By category: {stats['by_category']}")
    
    # Show retryable items
    retryable = dlq.get_retryable()
    print(f"\nRetryable items: {len(retryable)}")
    for item in retryable:
        print(f"  - {item.id}: {item.error.category.name}")
    
    # Show non-retryable items (validation errors)
    validation_failures = dlq.get_by_category(ErrorCategory.VALIDATION)
    print(f"\nValidation failures (non-retryable): {len(validation_failures)}")
    for item in validation_failures:
        print(f"  - {item.id}: {item.error.message}")
    
    print("=" * 70)


async def demo_error_categorization():
    """Demonstrate error categorization."""
    print("\n" + "=" * 70)
    print("Demo 4: Error Categorization")
    print("=" * 70)
    
    test_errors = [
        Exception("Invalid JSON in response"),
        Exception("Rate limit exceeded: 429"),
        Exception("Connection refused to api.example.com"),
        Exception("Request timeout after 30 seconds"),
        Exception("Out of memory"),
        Exception("Some unknown error"),
    ]
    
    print("\nCategorizing various errors:\n")
    
    for error in test_errors:
        categorized = categorize_error(error, {"text_length": 1000})
        print(f"  Original: {str(error)[:50]}")
        print(f"  → Category: {categorized.category.name}")
        print(f"  → Severity: {categorized.severity.value}")
        print(f"  → Retryable: {categorized.retryable}")
        print()
    
    print("=" * 70)


async def demo_partial_extraction():
    """Demonstrate partial extraction handling."""
    print("\n" + "=" * 70)
    print("Demo 5: Partial Extraction Handling")
    print("=" * 70)
    
    handler = PartialExtractionHandler(chunk_size=200)
    
    # Sample long text
    long_text = """
    Patient John Doe was admitted on January 15, 2024. He was prescribed
    Aspirin 100mg daily for heart condition. Dr. Smith ordered blood tests.
    The patient has a history of hypertension. Medications include Lisinopril
    10mg once daily. Allergies: penicillin. Next appointment scheduled for
    February 1, 2024 at 10:00 AM. Contact: john.doe@email.com
    """.strip()
    
    print(f"\nSample text length: {len(long_text)} characters")
    print("Chunk size: 200 characters\n")
    
    # Show how text would be chunked
    chunks = handler._split_text(long_text, 200)
    print(f"Text split into {len(chunks)} chunks:")
    for i, chunk in enumerate(chunks, 1):
        print(f"  Chunk {i}: {len(chunk)} chars - '{chunk[:60]}...'")
    
    # Simulate partial extraction result
    print("\nSimulating partial extraction results:")
    
    partial_result = PartialExtractionResult(
        successful=[
            {"class": "patient_name", "text": "John Doe"},
            {"class": "medication", "text": "Aspirin 100mg"},
            {"class": "date", "text": "January 15, 2024"},
            {"class": "medication", "text": "Lisinopril 10mg"},
        ],
        failed=[
            {"chunk_index": 1, "error": "Timeout"},
        ],
        metadata={
            "strategy": "chunked",
            "total_chunks": 3,
            "successful_chunks": 2
        }
    )
    
    print(f"\nExtraction Results:")
    print(f"  Strategy: {partial_result.metadata['strategy']}")
    print(f"  Total chunks: {partial_result.metadata['total_chunks']}")
    print(f"  Successful chunks: {partial_result.metadata['successful_chunks']}")
    print(f"\n  Successful extractions ({len(partial_result.successful)}):")
    for ext in partial_result.successful:
        print(f"    - {ext['class']}: {ext['text']}")
    
    print(f"\n  Failed chunks ({len(partial_result.failed)}):")
    for fail in partial_result.failed:
        print(f"    - Chunk {fail['chunk_index']}: {fail['error']}")
    
    print("\n" + "=" * 70)


async def demo_full_resilient_extraction():
    """Demonstrate the full resilient extractor in action."""
    print("\n" + "=" * 70)
    print("Demo 6: Full Resilient Extractor")
    print("=" * 70)
    
    prompt = """
    Extract medication information from clinical notes:
    - medication: Name of medication
    - dosage: Dosage amount and unit
    - frequency: How often taken
    - condition: Condition being treated
    """
    
    examples = [
        lx.data.ExampleData(
            text="Patient takes Aspirin 100mg daily for heart health.",
            extractions=[
                lx.data.Extraction(extraction_class="medication", extraction_text="Aspirin"),
                lx.data.Extraction(extraction_class="dosage", extraction_text="100mg"),
                lx.data.Extraction(extraction_class="frequency", extraction_text="daily"),
                lx.data.Extraction(extraction_class="condition", extraction_text="heart health"),
            ]
        )
    ]
    
    # Create extractor with all error handling features
    extractor = ResilientExtractor(
        prompt_description=prompt,
        examples=examples,
        retry_config=RetryConfig(max_attempts=3, base_delay_sec=0.5),
        circuit_config=CircuitBreakerConfig(
            failure_threshold=5,
            recovery_timeout_sec=5.0
        ),
        enable_partial=True
    )
    
    print("\nResilient Extractor Configuration:")
    print(f"  - Retry attempts: 3")
    print(f"  - Circuit breaker threshold: 5 failures")
    print(f"  - Partial extraction: Enabled")
    print(f"  - Dead letter queue: Enabled")
    
    # Simulate extraction (mock results for demo)
    print("\nSimulating extraction operations...")
    
    test_texts = [
        "Patient was prescribed Lisinopril 10mg daily for hypertension.",
        "Amoxicillin 500mg three times daily for bacterial infection.",
        "Metformin 1000mg twice daily for type 2 diabetes.",
    ]
    
    for i, text in enumerate(test_texts, 1):
        print(f"\n  Extraction {i}:")
        print(f"    Text: '{text[:50]}...'")
        
        # Simulate success/failure
        if i % 3 != 0:  # 2 out of 3 succeed
            print(f"    Status: ✓ Success")
            print(f"    Latency: {100 + i * 20}ms")
            extractor.metrics.record_extraction(success=True, latency_ms=100 + i * 20)
        else:
            print(f"    Status: ✗ Failed (simulated)")
            extractor.metrics.record_extraction(
                success=False,
                latency_ms=500,
                error_category=ErrorCategory.NETWORK
            )
    
    # Show health status
    print("\n" + "-" * 70)
    print("Health Status:")
    health = extractor.get_health_status()
    print(f"  Circuit state: {health['circuit_breaker']['state']}")
    print(f"  Success rate: {health['metrics']['success_rate_percent']}%")
    print(f"  Total requests: {health['metrics']['total_requests']}")
    print(f"  Healthy: {health['healthy']}")
    
    # Print metrics report
    extractor.metrics.print_report()
    
    print("=" * 70)


def print_best_practices():
    """Print best practices for error handling."""
    print("\n" + "=" * 70)
    print("Best Practices for Error Handling & Retry Strategies")
    print("=" * 70)
    
    practices = [
        ("Retry Configuration", [
            "Set max_attempts based on API rate limits (typically 3-5)",
            "Use exponential backoff to avoid overwhelming services",
            "Add jitter to prevent thundering herd problems",
            "Don't retry validation errors - they won't succeed",
        ]),
        ("Circuit Breaker", [
            "Set failure threshold based on normal error rates",
            "Use shorter recovery timeouts for non-critical services",
            "Monitor circuit state as a key health metric",
            "Always have a fallback when circuit is open",
        ]),
        ("Dead Letter Queue", [
            "Size DLQ based on expected failure rate and retention needs",
            "Export DLQ data regularly for analysis",
            "Set up alerts for DLQ growth (indicates systemic issues)",
            "Implement automated retry for transient failures",
        ]),
        ("Observability", [
            "Track success rate, latency percentiles, and error categories",
            "Set up alerts for success rate drops or latency spikes",
            "Log context with errors for easier debugging",
            "Use structured logging for better querying",
        ]),
        ("Partial Extraction", [
            "Enable for critical workflows where some data is better than none",
            "Use smaller chunks for better fault isolation",
            "Track partial success metrics separately",
            "Implement compensation logic for missing data",
        ]),
    ]
    
    for title, items in practices:
        print(f"\n{title}:")
        for item in items:
            print(f"  • {item}")
    
    print("\n" + "=" * 70)


async def main():
    """Main function demonstrating error handling patterns."""
    
    print("=" * 70)
    print("Pattern 009: Error Handling & Retry Strategies")
    print("=" * 70)
    print("\nThis pattern demonstrates:")
    print("  1. Retry with exponential backoff (tenacity-style)")
    print("  2. Circuit breaker pattern")
    print("  3. Dead letter queue for failed extractions")
    print("  4. Error categorization (validation, API, network)")
    print("  5. Partial extraction handling")
    print("  6. Logging/observability")
    print("=" * 70)
    
    # Run all demos
    await demo_retry_with_backoff()
    await demo_circuit_breaker()
    await demo_dead_letter_queue()
    await demo_error_categorization()
    await demo_partial_extraction()
    await demo_full_resilient_extraction()
    
    # Print best practices
    print_best_practices()
    
    # Summary
    print("\n" + "=" * 70)
    print("Summary: Error Handling & Retry Strategies")
    print("=" * 70)
    print("\nKey Takeaways:")
    print("  • Always implement retry with exponential backoff for API calls")
    print("  • Use circuit breakers to prevent cascade failures")
    print("  • Capture failed extractions in a dead letter queue for analysis")
    print("  • Categorize errors to apply appropriate handling strategies")
    print("  • Enable partial extraction to maximize data recovery")
    print("  • Monitor success rates, latency, and error categories")
    print("\nComponents Demonstrated:")
    print("  ✓ RetryHandler with configurable backoff")
    print("  ✓ CircuitBreaker with automatic recovery")
    print("  ✓ DeadLetterQueue for failure persistence")
    print("  ✓ Error categorization (5 categories)")
    print("  ✓ PartialExtractionHandler with chunking")
    print("  ✓ MetricsCollector for observability")
    print("  ✓ ResilientExtractor combining all patterns")
    print("\n" + "=" * 70)
    print("Pattern 009 demonstration complete!")
    print("=" * 70)
    
    return 0


if __name__ == "__main__":
    exit(asyncio.run(main()))
