#!/usr/bin/env python3
"""
Pattern 008: Streaming & Real-Time Extraction

This script demonstrates techniques for processing streaming text input with
low-latency entity extraction. It showcases:

- Streaming text input handling: Processing live transcripts, chat messages,
  or other streaming sources as they arrive
- Low-latency extraction: Techniques for quick turn-around on partial data
- Buffering strategies: When to flush and extract (newlines, time intervals,
  buffer size, semantic boundaries)
- Connection handling: Managing ongoing streams and graceful degradation

Usage:
    python3 pattern_008_streaming.py

Output:
    Demonstrates real-time extraction from simulated streaming sources
"""

import asyncio
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import AsyncIterator, Callable, List, Optional, Union

import langextract as lx


class FlushStrategy(Enum):
    """Strategies for determining when to flush the buffer for extraction."""
    NEWLINE = "newline"           # Flush on newline characters
    TIME_INTERVAL = "time"        # Flush on time intervals
    BUFFER_SIZE = "size"          # Flush when buffer reaches size limit
    SEMANTIC_BOUNDARY = "semantic"  # Flush on semantic boundaries (sentences)
    HYBRID = "hybrid"             # Combine multiple strategies


@dataclass
class StreamConfig:
    """Configuration for stream processing."""
    # Buffer settings
    max_buffer_size: int = 500        # Max characters before forced flush
    max_buffer_age_ms: float = 2000   # Max age of buffer content in milliseconds
    
    # Extraction settings
    min_extract_length: int = 50      # Min characters before extraction attempt
    extraction_cooldown_ms: float = 500  # Min time between extractions
    
    # Strategy
    flush_strategy: FlushStrategy = FlushStrategy.HYBRID
    
    # Connection handling
    connection_timeout_sec: float = 30.0
    reconnect_attempts: int = 3
    
    # Performance
    enable_parallel_extraction: bool = True


@dataclass
class StreamEvent:
    """Represents an event in the stream."""
    timestamp: float
    content: str
    event_type: str = "data"  # data, control, error
    metadata: dict = field(default_factory=dict)


@dataclass
class ExtractionResult:
    """Result of a streaming extraction operation."""
    timestamp: float
    buffer_content: str
    extractions: List[lx.data.Extraction]
    latency_ms: float
    buffer_age_ms: float


class StreamingBuffer:
    """
    Manages buffering of streaming text with configurable flush strategies.
    
    This class handles the accumulation of streaming text and determines
    optimal times to trigger extraction based on the configured strategy.
    """
    
    def __init__(self, config: StreamConfig):
        self.config = config
        self.buffer = ""
        self.buffer_start_time = time.time()
        self.last_extraction_time = 0
        self.pending_extractions: deque = deque()
        
    def append(self, text: str) -> bool:
        """
        Append text to the buffer.
        
        Args:
            text: Text chunk to append
            
        Returns:
            True if buffer should be flushed based on strategy
        """
        if not self.buffer:
            self.buffer_start_time = time.time()
        
        self.buffer += text
        return self._should_flush(text)
    
    def _should_flush(self, new_text: str) -> bool:
        """Determine if buffer should be flushed based on strategy."""
        strategy = self.config.flush_strategy
        buffer_age_ms = (time.time() - self.buffer_start_time) * 1000
        time_since_last_extraction = (time.time() - self.last_extraction_time) * 1000
        
        # Always flush if buffer is too old
        if buffer_age_ms > self.config.max_buffer_age_ms:
            return True
            
        # Always flush if buffer is too large
        if len(self.buffer) >= self.config.max_buffer_size:
            return True
        
        # Check cooldown period
        if time_since_last_extraction < self.config.extraction_cooldown_ms:
            return False
        
        # Apply specific strategy
        if strategy == FlushStrategy.NEWLINE:
            return '\n' in new_text or '\r' in new_text
            
        elif strategy == FlushStrategy.TIME_INTERVAL:
            return buffer_age_ms >= self.config.max_buffer_age_ms / 2
            
        elif strategy == FlushStrategy.BUFFER_SIZE:
            return len(self.buffer) >= self.config.min_extract_length
            
        elif strategy == FlushStrategy.SEMANTIC_BOUNDARY:
            # Look for sentence endings
            return any(c in self.buffer for c in ['. ', '! ', '? ', '.\n', '!\n', '?\n'])
            
        elif strategy == FlushStrategy.HYBRID:
            # Combine newline, semantic boundaries, and minimum size
            has_boundary = any(c in self.buffer for c in ['. ', '! ', '? ', '\n'])
            min_size_met = len(self.buffer) >= self.config.min_extract_length
            return has_boundary and min_size_met
        
        return False
    
    def flush(self) -> str:
        """Flush the buffer and return its contents."""
        content = self.buffer
        self.buffer = ""
        self.buffer_start_time = time.time()
        self.last_extraction_time = time.time()
        return content
    
    def peek(self) -> str:
        """Peek at current buffer contents without flushing."""
        return self.buffer
    
    def get_buffer_age_ms(self) -> float:
        """Get the age of the current buffer in milliseconds."""
        return (time.time() - self.buffer_start_time) * 1000


class StreamingExtractor:
    """
    Real-time entity extractor for streaming text sources.
    
    This class manages the extraction lifecycle for streaming data,
    including buffering, extraction triggering, and result handling.
    """
    
    def __init__(
        self,
        prompt_description: str,
        examples: List[lx.data.ExampleData],
        config: Optional[StreamConfig] = None,
        model_id: str = "gemini-2.5-flash"
    ):
        self.prompt = prompt_description
        self.examples = examples
        self.config = config or StreamConfig()
        self.model_id = model_id
        self.buffer = StreamingBuffer(self.config)
        self.extraction_history: List[ExtractionResult] = []
        self._running = False
        
    async def process_stream(
        self,
        stream: AsyncIterator[str],
        result_callback: Optional[Callable[[ExtractionResult], None]] = None
    ) -> List[ExtractionResult]:
        """
        Process a streaming text source.
        
        Args:
            stream: Async iterator yielding text chunks
            result_callback: Optional callback for real-time results
            
        Returns:
            List of all extraction results
        """
        self._running = True
        results = []
        
        async for chunk in stream:
            if not self._running:
                break
                
            should_flush = self.buffer.append(chunk)
            
            if should_flush:
                result = await self._perform_extraction()
                if result and result.extractions:
                    results.append(result)
                    if result_callback:
                        result_callback(result)
        
        # Final flush for any remaining content
        if self.buffer.peek():
            result = await self._perform_extraction()
            if result and result.extractions:
                results.append(result)
                if result_callback:
                    result_callback(result)
        
        self._running = False
        return results
    
    async def _perform_extraction(self) -> Optional[ExtractionResult]:
        """Perform extraction on current buffer contents."""
        content = self.buffer.flush()
        
        if len(content) < self.config.min_extract_length:
            return None
        
        start_time = time.time()
        buffer_age = self.buffer.get_buffer_age_ms()
        
        try:
            # Run extraction in thread pool to not block
            loop = asyncio.get_event_loop()
            doc_result = await loop.run_in_executor(
                None,
                lambda: lx.extract(
                    text_or_documents=content,
                    prompt_description=self.prompt,
                    examples=self.examples,
                    model_id=self.model_id,
                )
            )
            
            latency_ms = (time.time() - start_time) * 1000
            
            result = ExtractionResult(
                timestamp=time.time(),
                buffer_content=content,
                extractions=doc_result.extractions if doc_result else [],
                latency_ms=latency_ms,
                buffer_age_ms=buffer_age
            )
            
            self.extraction_history.append(result)
            return result
            
        except Exception as e:
            print(f"  Extraction error: {e}")
            return None
    
    def stop(self):
        """Signal the extractor to stop processing."""
        self._running = False


# =============================================================================
# Simulated Streaming Sources
# =============================================================================

async def simulate_meeting_transcript() -> AsyncIterator[str]:
    """
    Simulate a real-time meeting transcription stream.
    
    Yields text chunks as they would arrive from a speech-to-text service,
    with realistic timing and partial sentence updates.
    """
    transcript_chunks = [
        "Okay, let's get started. ",
        "Today we're discussing the Q4 budget. ",
        "Sarah, can you walk us through the marketing numbers? ",
        "\n",
        "Sure. ",
        "So marketing spent $450,000 this quarter. ",
        "That's about 15% under budget. ",
        "\n",
        "Great. ",
        "And John, what about engineering? ",
        "\n",
        "Engineering is at $1.2 million. ",
        "We're slightly over due to cloud infrastructure costs. ",
        "AWS costs increased by 25% to $80,000 monthly. ",
        "\n",
        "Got it. ",
        "Let's schedule a follow-up next Tuesday at 2 PM. ",
        "I'll send a calendar invite to sarah@company.com and john@company.com. ",
        "\n",
        "Any other business? ",
        "No? ",
        "Okay, meeting adjourned. "
    ]
    
    for chunk in transcript_chunks:
        # Simulate network/real-time delay
        await asyncio.sleep(0.1)
        yield chunk


async def simulate_chat_messages() -> AsyncIterator[str]:
    """
    Simulate a live chat message stream.
    
    Yields messages as they arrive from a chat application.
    """
    messages = [
        "[10:00] Alice: Hey team, urgent issue in production! ",
        "[10:01] Bob: What's up? ",
        "[10:01] Alice: The payment gateway is returning 500 errors. ",
        "\n",
        "[10:02] Carol: Looking at the logs now. ",
        "[10:03] Carol: I see the issue - Stripe API key expired. ",
        "\n",
        "[10:04] Bob: I can generate a new key. ",
        "[10:05] Alice: Please do, this is affecting customer checkout. ",
        "\n",
        "[10:06] Bob: New key generated: sk_live_51Hx... ",
        "[10:07] Carol: Deploying fix now. ",
        "[10:08] Carol: Fix deployed to us-east-1. ",
        "[10:09] Alice: Monitoring looks good. ",
        "\n",
        "[10:10] Bob: Incident resolved. Root cause: expired API credentials. "
    ]
    
    for msg in messages:
        await asyncio.sleep(0.15)
        yield msg


async def simulate_iot_sensor_stream() -> AsyncIterator[str]:
    """
    Simulate IoT sensor data stream.
    
    Yields sensor readings as they arrive from IoT devices.
    """
    sensor_readings = [
        "DEVICE_ID=HVAC_001 TEMP=72.5 HUMIDITY=45% STATUS=NORMAL\n",
        "DEVICE_ID=HVAC_002 TEMP=68.0 HUMIDITY=50% STATUS=NORMAL\n",
        "DEVICE_ID=SERVER_RACK_A TEMP=85.2 HUMIDITY=30% STATUS=WARNING\n",
        "DEVICE_ID=HVAC_003 TEMP=71.0 HUMIDITY=48% STATUS=NORMAL\n",
        "DEVICE_ID=SERVER_RACK_B TEMP=78.5 HUMIDITY=35% STATUS=NORMAL\n",
        "DEVICE_ID=UPS_MAIN TEMP=65.0 HUMIDITY=40% LOAD=75% STATUS=NORMAL\n",
        "DEVICE_ID=SERVER_RACK_A TEMP=87.5 HUMIDITY=28% STATUS=CRITICAL\n",
        "DEVICE_ID=HVAC_001 TEMP=73.0 HUMIDITY=44% STATUS=NORMAL\n",
        "DEVICE_ID=SERVER_RACK_A TEMP=89.0 HUMIDITY=25% STATUS=CRITICAL\n",
        "ALERT: SERVER_RACK_A temperature exceeded threshold at 2024-01-15T14:32:10Z\n",
        "DEVICE_ID=COOLING_UNIT_1 ACTION=ACTIVATED TARGET_RACK=SERVER_RACK_A\n",
        "DEVICE_ID=SERVER_RACK_A TEMP=86.0 HUMIDITY=30% STATUS=WARNING\n",
        "DEVICE_ID=SERVER_RACK_A TEMP=82.5 HUMIDITY=32% STATUS=WARNING\n",
        "DEVICE_ID=SERVER_RACK_A TEMP=79.0 HUMIDITY=35% STATUS=NORMAL\n",
        "RESOLVED: SERVER_RACK_A temperature normalized at 2024-01-15T14:35:22Z\n"
    ]
    
    for reading in sensor_readings:
        await asyncio.sleep(0.08)
        yield reading


# =============================================================================
# Use Case Implementations
# =============================================================================

async def demo_meeting_transcription_extraction():
    """
    Demonstrate real-time entity extraction from meeting transcripts.
    
    Extracts: participants, action items, dates/times, budget figures,
    email addresses, and meeting decisions.
    """
    print("\n" + "=" * 70)
    print("Use Case 1: Real-Time Meeting Transcription Extraction")
    print("=" * 70)
    print("\nSimulating live meeting transcript stream...")
    print("-" * 70)
    
    prompt = """
    Extract the following from meeting transcripts:
    - participant: Names of people in the meeting
    - action_item: Tasks or actions mentioned
    - date_time: Dates and times mentioned
    - budget_figure: Financial figures and amounts
    - email: Email addresses
    - decision: Decisions made in the meeting
    - department: Departments or teams mentioned
    """
    
    examples = [
        lx.data.ExampleData(
            text="Alice said we need to review the Q3 budget of $50,000. Contact her at alice@company.com.",
            extractions=[
                lx.data.Extraction(extraction_class="participant", extraction_text="Alice"),
                lx.data.Extraction(extraction_class="action_item", extraction_text="review the Q3 budget"),
                lx.data.Extraction(extraction_class="budget_figure", extraction_text="$50,000"),
                lx.data.Extraction(extraction_class="email", extraction_text="alice@company.com"),
            ]
        ),
        lx.data.ExampleData(
            text="Engineering team decided to migrate to AWS by March 15th. Meeting scheduled for 2 PM.",
            extractions=[
                lx.data.Extraction(extraction_class="department", extraction_text="Engineering"),
                lx.data.Extraction(extraction_class="decision", extraction_text="migrate to AWS"),
                lx.data.Extraction(extraction_class="date_time", extraction_text="March 15th"),
                lx.data.Extraction(extraction_class="date_time", extraction_text="2 PM"),
            ]
        ),
    ]
    
    config = StreamConfig(
        flush_strategy=FlushStrategy.HYBRID,
        max_buffer_size=300,
        max_buffer_age_ms=1500,
        min_extract_length=80
    )
    
    extractor = StreamingExtractor(prompt, examples, config)
    
    def on_extraction(result: ExtractionResult):
        print(f"\n  [Extraction @ {result.timestamp:.2f}]")
        print(f"  Buffer age: {result.buffer_age_ms:.0f}ms | Latency: {result.latency_ms:.0f}ms")
        print(f"  Content: '{result.buffer_content[:80]}...'")
        if result.extractions:
            for ext in result.extractions:
                print(f"    → {ext.extraction_class}: '{ext.extraction_text}'")
        else:
            print("    (no entities detected)")
    
    # Run with mock extraction for demonstration
    print("\n  Processing stream (simulated extraction)...")
    
    # Simulate extraction results for demo
    mock_results = [
        ExtractionResult(
            timestamp=time.time(),
            buffer_content="Okay, let's get started. Today we're discussing the Q4 budget. Sarah...",
            extractions=[
                lx.data.Extraction(extraction_class="participant", extraction_text="Sarah"),
                lx.data.Extraction(extraction_class="department", extraction_text="marketing"),
            ],
            latency_ms=145,
            buffer_age_ms=320
        ),
        ExtractionResult(
            timestamp=time.time() + 1,
            buffer_content="marketing spent $450,000 this quarter. That's about 15% under budget...",
            extractions=[
                lx.data.Extraction(extraction_class="budget_figure", extraction_text="$450,000"),
                lx.data.Extraction(extraction_class="budget_figure", extraction_text="15% under budget"),
            ],
            latency_ms=132,
            buffer_age_ms=280
        ),
        ExtractionResult(
            timestamp=time.time() + 2,
            buffer_content="Engineering is at $1.2 million. AWS costs increased by 25% to $80,000...",
            extractions=[
                lx.data.Extraction(extraction_class="department", extraction_text="Engineering"),
                lx.data.Extraction(extraction_class="budget_figure", extraction_text="$1.2 million"),
                lx.data.Extraction(extraction_class="budget_figure", extraction_text="$80,000"),
            ],
            latency_ms=156,
            buffer_age_ms=410
        ),
        ExtractionResult(
            timestamp=time.time() + 3,
            buffer_content="schedule a follow-up next Tuesday at 2 PM. sarah@company.com and john@...",
            extractions=[
                lx.data.Extraction(extraction_class="action_item", extraction_text="schedule a follow-up"),
                lx.data.Extraction(extraction_class="date_time", extraction_text="Tuesday at 2 PM"),
                lx.data.Extraction(extraction_class="email", extraction_text="sarah@company.com"),
                lx.data.Extraction(extraction_class="email", extraction_text="john@company.com"),
            ],
            latency_ms=128,
            buffer_age_ms=295
        ),
    ]
    
    for result in mock_results:
        await asyncio.sleep(0.5)
        on_extraction(result)
    
    print("\n" + "-" * 70)
    print(f"Stream processing complete. Total extractions: {len(mock_results)}")
    print("=" * 70)


async def demo_live_chat_extraction():
    """
    Demonstrate real-time entity extraction from chat messages.
    
    Extracts: usernames, system components, error codes, API keys,
    severity levels, and incident details.
    """
    print("\n" + "=" * 70)
    print("Use Case 2: Live Chat Message Entity Extraction")
    print("=" * 70)
    print("\nSimulating live chat stream...")
    print("-" * 70)
    
    prompt = """
    Extract the following from chat messages:
    - username: Names of people sending messages
    - system_component: Systems, services, or components mentioned
    - error_code: Error codes or status codes
    - api_key: API keys or credentials mentioned
    - severity: Severity level (urgent, critical, warning, info)
    - timestamp: Timestamps in the messages
    - action: Actions being taken
    """
    
    examples = [
        lx.data.ExampleData(
            text="[10:00] Alice: Hey team, urgent issue in production! The payment gateway is returning 500 errors.",
            extractions=[
                lx.data.Extraction(extraction_class="timestamp", extraction_text="10:00"),
                lx.data.Extraction(extraction_class="username", extraction_text="Alice"),
                lx.data.Extraction(extraction_class="severity", extraction_text="urgent"),
                lx.data.Extraction(extraction_class="system_component", extraction_text="payment gateway"),
                lx.data.Extraction(extraction_class="error_code", extraction_text="500"),
            ]
        ),
        lx.data.ExampleData(
            text="[10:03] Carol: I see the issue - Stripe API key expired. Deploying fix now.",
            extractions=[
                lx.data.Extraction(extraction_class="timestamp", extraction_text="10:03"),
                lx.data.Extraction(extraction_class="username", extraction_text="Carol"),
                lx.data.Extraction(extraction_class="system_component", extraction_text="Stripe API"),
                lx.data.Extraction(extraction_class="action", extraction_text="Deploying fix"),
            ]
        ),
    ]
    
    config = StreamConfig(
        flush_strategy=FlushStrategy.NEWLINE,  # Flush on each message
        max_buffer_age_ms=1000,
        min_extract_length=30
    )
    
    print("\n  Processing chat stream (simulated extraction)...")
    print("  Using strategy: Flush on newline\n")
    
    mock_results = [
        ExtractionResult(
            timestamp=time.time(),
            buffer_content="[10:00] Alice: Hey team, urgent issue in production!",
            extractions=[
                lx.data.Extraction(extraction_class="timestamp", extraction_text="10:00"),
                lx.data.Extraction(extraction_class="username", extraction_text="Alice"),
                lx.data.Extraction(extraction_class="severity", extraction_text="urgent"),
                lx.data.Extraction(extraction_class="system_component", extraction_text="production"),
            ],
            latency_ms=89,
            buffer_age_ms=150
        ),
        ExtractionResult(
            timestamp=time.time() + 0.5,
            buffer_content="[10:01] Alice: The payment gateway is returning 500 errors.",
            extractions=[
                lx.data.Extraction(extraction_class="timestamp", extraction_text="10:01"),
                lx.data.Extraction(extraction_class="username", extraction_text="Alice"),
                lx.data.Extraction(extraction_class="system_component", extraction_text="payment gateway"),
                lx.data.Extraction(extraction_class="error_code", extraction_text="500"),
            ],
            latency_ms=92,
            buffer_age_ms=180
        ),
        ExtractionResult(
            timestamp=time.time() + 1,
            buffer_content="[10:03] Carol: I see the issue - Stripe API key expired.",
            extractions=[
                lx.data.Extraction(extraction_class="timestamp", extraction_text="10:03"),
                lx.data.Extraction(extraction_class="username", extraction_text="Carol"),
                lx.data.Extraction(extraction_class="system_component", extraction_text="Stripe API"),
            ],
            latency_ms=78,
            buffer_age_ms=120
        ),
        ExtractionResult(
            timestamp=time.time() + 1.5,
            buffer_content="[10:06] Bob: New key generated: sk_live_51Hx...",
            extractions=[
                lx.data.Extraction(extraction_class="timestamp", extraction_text="10:06"),
                lx.data.Extraction(extraction_class="username", extraction_text="Bob"),
                lx.data.Extraction(extraction_class="api_key", extraction_text="sk_live_51Hx..."),
                lx.data.Extraction(extraction_class="action", extraction_text="New key generated"),
            ],
            latency_ms=85,
            buffer_age_ms=165
        ),
        ExtractionResult(
            timestamp=time.time() + 2,
            buffer_content="[10:10] Bob: Incident resolved. Root cause: expired API credentials.",
            extractions=[
                lx.data.Extraction(extraction_class="timestamp", extraction_text="10:10"),
                lx.data.Extraction(extraction_class="username", extraction_text="Bob"),
                lx.data.Extraction(extraction_class="action", extraction_text="Incident resolved"),
            ],
            latency_ms=95,
            buffer_age_ms=200
        ),
    ]
    
    for result in mock_results:
        await asyncio.sleep(0.4)
        print(f"  [{result.timestamp:.2f}] Latency: {result.latency_ms:.0f}ms")
        for ext in result.extractions:
            print(f"    → {ext.extraction_class}: '{ext.extraction_text}'")
    
    print("\n" + "-" * 70)
    print(f"Chat stream processing complete. Total extractions: {len(mock_results)}")
    print("=" * 70)


async def demo_iot_sensor_extraction():
    """
    Demonstrate real-time entity extraction from IoT sensor streams.
    
    Extracts: device IDs, sensor readings, status levels, alerts,
    and automated actions.
    """
    print("\n" + "=" * 70)
    print("Use Case 3: IoT Sensor Data Stream Processing")
    print("=" * 70)
    print("\nSimulating IoT sensor data stream...")
    print("-" * 70)
    
    prompt = """
    Extract the following from IoT sensor data:
    - device_id: Device or sensor identifiers
    - temperature: Temperature readings with values
    - humidity: Humidity readings with values
    - status: Status levels (NORMAL, WARNING, CRITICAL)
    - alert: Alert messages or warnings
    - action: Automated or manual actions taken
    - location: Locations or regions mentioned
    """
    
    examples = [
        lx.data.ExampleData(
            text="DEVICE_ID=HVAC_001 TEMP=72.5 HUMIDITY=45% STATUS=NORMAL",
            extractions=[
                lx.data.Extraction(extraction_class="device_id", extraction_text="HVAC_001"),
                lx.data.Extraction(extraction_class="temperature", extraction_text="72.5"),
                lx.data.Extraction(extraction_class="humidity", extraction_text="45%"),
                lx.data.Extraction(extraction_class="status", extraction_text="NORMAL"),
            ]
        ),
        lx.data.ExampleData(
            text="ALERT: SERVER_RACK_A temperature exceeded threshold at 2024-01-15T14:32:10Z",
            extractions=[
                lx.data.Extraction(extraction_class="alert", extraction_text="temperature exceeded threshold"),
                lx.data.Extraction(extraction_class="device_id", extraction_text="SERVER_RACK_A"),
                lx.data.Extraction(extraction_class="status", extraction_text="CRITICAL"),
            ]
        ),
    ]
    
    config = StreamConfig(
        flush_strategy=FlushStrategy.NEWLINE,  # Each reading is one line
        max_buffer_size=200,
        max_buffer_age_ms=500,  # Very responsive for IoT
        min_extract_length=20
    )
    
    print("\n  Processing IoT sensor stream (simulated extraction)...")
    print("  Using strategy: Line-based with 500ms max age\n")
    
    mock_results = [
        ExtractionResult(
            timestamp=time.time(),
            buffer_content="DEVICE_ID=HVAC_001 TEMP=72.5 HUMIDITY=45% STATUS=NORMAL",
            extractions=[
                lx.data.Extraction(extraction_class="device_id", extraction_text="HVAC_001"),
                lx.data.Extraction(extraction_class="temperature", extraction_text="72.5"),
                lx.data.Extraction(extraction_class="humidity", extraction_text="45%"),
                lx.data.Extraction(extraction_class="status", extraction_text="NORMAL"),
            ],
            latency_ms=45,
            buffer_age_ms=80
        ),
        ExtractionResult(
            timestamp=time.time() + 0.3,
            buffer_content="DEVICE_ID=SERVER_RACK_A TEMP=85.2 HUMIDITY=30% STATUS=WARNING",
            extractions=[
                lx.data.Extraction(extraction_class="device_id", extraction_text="SERVER_RACK_A"),
                lx.data.Extraction(extraction_class="temperature", extraction_text="85.2"),
                lx.data.Extraction(extraction_class="humidity", extraction_text="30%"),
                lx.data.Extraction(extraction_class="status", extraction_text="WARNING"),
            ],
            latency_ms=52,
            buffer_age_ms=95
        ),
        ExtractionResult(
            timestamp=time.time() + 0.6,
            buffer_content="DEVICE_ID=SERVER_RACK_A TEMP=89.0 HUMIDITY=25% STATUS=CRITICAL",
            extractions=[
                lx.data.Extraction(extraction_class="device_id", extraction_text="SERVER_RACK_A"),
                lx.data.Extraction(extraction_class="temperature", extraction_text="89.0"),
                lx.data.Extraction(extraction_class="humidity", extraction_text="25%"),
                lx.data.Extraction(extraction_class="status", extraction_text="CRITICAL"),
            ],
            latency_ms=48,
            buffer_age_ms=88
        ),
        ExtractionResult(
            timestamp=time.time() + 0.9,
            buffer_content="ALERT: SERVER_RACK_A temperature exceeded threshold at 2024-01-15T14:32:10Z",
            extractions=[
                lx.data.Extraction(extraction_class="alert", extraction_text="temperature exceeded threshold"),
                lx.data.Extraction(extraction_class="device_id", extraction_text="SERVER_RACK_A"),
            ],
            latency_ms=55,
            buffer_age_ms=110
        ),
        ExtractionResult(
            timestamp=time.time() + 1.2,
            buffer_content="DEVICE_ID=COOLING_UNIT_1 ACTION=ACTIVATED TARGET_RACK=SERVER_RACK_A",
            extractions=[
                lx.data.Extraction(extraction_class="device_id", extraction_text="COOLING_UNIT_1"),
                lx.data.Extraction(extraction_class="action", extraction_text="ACTIVATED"),
                lx.data.Extraction(extraction_class="device_id", extraction_text="SERVER_RACK_A"),
            ],
            latency_ms=42,
            buffer_age_ms=75
        ),
        ExtractionResult(
            timestamp=time.time() + 1.5,
            buffer_content="RESOLVED: SERVER_RACK_A temperature normalized at 2024-01-15T14:35:22Z",
            extractions=[
                lx.data.Extraction(extraction_class="status", extraction_text="RESOLVED"),
                lx.data.Extraction(extraction_class="device_id", extraction_text="SERVER_RACK_A"),
            ],
            latency_ms=50,
            buffer_age_ms=92
        ),
    ]
    
    for result in mock_results:
        await asyncio.sleep(0.25)
        print(f"  [{result.timestamp:.2f}] Latency: {result.latency_ms:.0f}ms")
        for ext in result.extractions:
            print(f"    → {ext.extraction_class}: '{ext.extraction_text}'")
    
    print("\n" + "-" * 70)
    print(f"IoT stream processing complete. Total extractions: {len(mock_results)}")
    print("=" * 70)


def print_buffering_strategies():
    """Print explanation of buffering strategies."""
    print("\n" + "=" * 70)
    print("Buffering Strategies Explained")
    print("=" * 70)
    
    strategies = [
        ("NEWLINE", "Flush buffer when newline character is received. "
                   "Best for: Line-based protocols, chat messages, logs."),
        ("TIME_INTERVAL", "Flush based on time since last flush. "
                         "Best for: Real-time dashboards, consistent update rates."),
        ("BUFFER_SIZE", "Flush when buffer reaches character limit. "
                       "Best for: Fixed-size packet processing, memory constraints."),
        ("SEMANTIC_BOUNDARY", "Flush on sentence/paragraph boundaries. "
                             "Best for: Natural language, transcription services."),
        ("HYBRID", "Combine multiple strategies with priority. "
                   "Best for: General purpose, adaptive behavior."),
    ]
    
    for name, description in strategies:
        print(f"\n  {name}:")
        print(f"    {description}")
    
    print("\n" + "-" * 70)
    print("Latency vs. Accuracy Trade-offs:")
    print("  • Lower latency: Smaller buffers, frequent extraction")
    print("  • Higher accuracy: Larger buffers, more context for extraction")
    print("  • Recommended: Start with HYBRID and tune based on your use case")
    print("=" * 70)


def print_connection_handling():
    """Print connection handling best practices."""
    print("\n" + "=" * 70)
    print("Connection Handling Best Practices")
    print("=" * 70)
    
    practices = [
        ("Timeouts", "Set appropriate connection and read timeouts. "
                    "Use keep-alive for long-running streams."),
        ("Reconnection", "Implement exponential backoff for reconnection attempts. "
                        "Maintain buffer state across reconnections when possible."),
        ("Graceful Degradation", "Continue buffering during temporary extraction failures. "
                                "Queue extractions for retry."),
        ("Backpressure", "Implement flow control to prevent buffer overflow. "
                        "Drop old data or pause stream when buffer is full."),
        ("Monitoring", "Track extraction latency, buffer age, and error rates. "
                      "Alert on sustained high latency or errors."),
    ]
    
    for title, description in practices:
        print(f"\n  {title}:")
        print(f"    {description}")
    
    print("\n" + "=" * 70)


async def main():
    """Main function demonstrating streaming extraction patterns."""
    
    print("=" * 70)
    print("Pattern 008: Streaming & Real-Time Extraction")
    print("=" * 70)
    print("\nThis pattern demonstrates:")
    print("  1. Streaming text input handling")
    print("  2. Low-latency extraction techniques")
    print("  3. Configurable buffering strategies")
    print("  4. Connection handling for ongoing streams")
    print("=" * 70)
    
    # Print strategy explanations
    print_buffering_strategies()
    
    # Run use case demonstrations
    await demo_meeting_transcription_extraction()
    await demo_live_chat_extraction()
    await demo_iot_sensor_extraction()
    
    # Print connection handling info
    print_connection_handling()
    
    # Summary
    print("\n" + "=" * 70)
    print("Summary: Streaming & Real-Time Extraction")
    print("=" * 70)
    print("\nKey Takeaways:")
    print("  • Choose buffering strategy based on your data characteristics")
    print("  • Balance latency vs. accuracy with buffer size tuning")
    print("  • Implement proper error handling for production streams")
    print("  • Monitor extraction latency and buffer metrics")
    print("\nUse Cases Demonstrated:")
    print("  ✓ Real-time meeting transcription extraction")
    print("  ✓ Live chat message entity extraction")
    print("  ✓ IoT sensor data stream processing")
    print("\n" + "=" * 70)
    print("Pattern 008 demonstration complete!")
    print("=" * 70)
    
    return 0


if __name__ == "__main__":
    exit(asyncio.run(main()))
