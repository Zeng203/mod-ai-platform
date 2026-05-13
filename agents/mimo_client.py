"""
MiMo API Client

Client wrapper for Xiaomi MiMo API, providing:
- Authentication and token management
- Rate limiting and retry logic
- Response parsing and error handling
- Async/await support
"""

import os
import json
import time
import asyncio
import logging
from typing import Dict, List, Optional, Any, AsyncIterator
from dataclasses import dataclass, field
from enum import Enum

import httpx

logger = logging.getLogger(__name__)

class MiMoModel(Enum):
    """Available MiMo models."""
    MIMO_V2_5_PRO = "mimo-v2.5-pro"
    MIMO_V2_5_FLASH = "mimo-v2.5-flash"
    MIMO_V2_5_PLUS = "mimo-v2.5-plus"

@dataclass
class MiMoMessage:
    """Message in MiMo conversation."""
    role: str  # "system", "user", "assistant"
    content: str
    name: Optional[str] = None

@dataclass
class MiMoResponse:
    """Response from MiMo API."""
    id: str
    model: str
    content: str
    reasoning: Optional[str] = None
    usage: Dict[str, int] = field(default_factory=dict)
    finish_reason: str = "stop"
    created: int = 0

@dataclass
class MiMoConfig:
    """Configuration for MiMo API client."""
    api_key: str
    base_url: str = "https://api.token-plan-cn.xiaomimimo.com/v1"
    model: MiMoModel = MiMoModel.MIMO_V2_5_PRO
    max_retries: int = 3
    timeout: float = 60.0
    rate_limit_rpm: int = 60
    rate_limit_tpm: int = 100000

class MiMoClient:
    """
    Client for Xiaomi MiMo API.
    
    Provides async interface for MiMo API calls with:
    - Automatic retry on failures
    - Rate limiting
    - Token counting
    - Streaming support
    
    Usage:
        client = MiMoClient(api_key="your_key")
        response = await client.chat("Hello, MiMo!")
        print(response.content)
    """
    
    def __init__(self, config: Optional[MiMoConfig] = None, api_key: Optional[str] = None):
        """
        Initialize MiMo client.
        
        Args:
            config: MiMoConfig object
            api_key: API key (alternative to config)
        """
        if config:
            self.config = config
        else:
            self.config = MiMoConfig(
                api_key=api_key or os.getenv("MIMO_API_KEY", "")
            )
        
        if not self.config.api_key:
            raise ValueError("MiMo API key is required")
        
        self._client: Optional[httpx.AsyncClient] = None
        self._last_request_time = 0.0
        self._request_count = 0
        self._token_count = 0
        
        logger.info(f"MiMoClient initialized with model: {self.config.model.value}")
    
    async def __aenter__(self):
        """Async context manager entry."""
        await self._ensure_client()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.close()
    
    async def _ensure_client(self):
        """Ensure HTTP client is initialized."""
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self.config.base_url,
                headers={
                    "Authorization": f"Bearer {self.config.api_key}",
                    "Content-Type": "application/json"
                },
                timeout=self.config.timeout
            )
    
    async def close(self):
        """Close the HTTP client."""
        if self._client:
            await self._client.aclose()
            self._client = None
    
    async def chat(self, message: str, system_prompt: Optional[str] = None,
                   model: Optional[MiMoModel] = None) -> MiMoResponse:
        """
        Send a chat message to MiMo.
        
        Args:
            message: User message
            system_prompt: Optional system prompt
            model: Optional model override
            
        Returns:
            MiMoResponse with the assistant's reply
        """
        messages = []
        
        if system_prompt:
            messages.append(MiMoMessage(role="system", content=system_prompt))
        
        messages.append(MiMoMessage(role="user", content=message))
        
        return await self.chat_completion(messages, model=model)
    
    async def chat_completion(self, messages: List[MiMoMessage],
                              model: Optional[MiMoModel] = None,
                              temperature: float = 0.7,
                              max_tokens: int = 4096) -> MiMoResponse:
        """
        Send a chat completion request.
        
        Args:
            messages: List of messages
            model: Optional model override
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            
        Returns:
            MiMoResponse with the assistant's reply
        """
        await self._ensure_client()
        await self._rate_limit()
        
        model_name = (model or self.config.model).value
        
        request_data = {
            "model": model_name,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens
        }
        
        for attempt in range(self.config.max_retries):
            try:
                response = await self._client.post(
                    "/chat/completions",
                    json=request_data
                )
                response.raise_for_status()
                
                data = response.json()
                
                mimo_response = MiMoResponse(
                    id=data.get("id", ""),
                    model=data.get("model", model_name),
                    content=data["choices"][0]["message"]["content"],
                    reasoning=data["choices"][0]["message"].get("reasoning"),
                    usage=data.get("usage", {}),
                    finish_reason=data["choices"][0].get("finish_reason", "stop"),
                    created=data.get("created", 0)
                )
                
                # Update token count
                self._token_count += mimo_response.usage.get("total_tokens", 0)
                
                logger.debug(f"MiMo response: {len(mimo_response.content)} chars, "
                           f"tokens: {mimo_response.usage.get('total_tokens', 0)}")
                
                return mimo_response
                
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 429:  # Rate limit
                    wait_time = 2 ** attempt
                    logger.warning(f"Rate limited, waiting {wait_time}s...")
                    await asyncio.sleep(wait_time)
                    continue
                elif e.response.status_code >= 500:  # Server error
                    if attempt < self.config.max_retries - 1:
                        wait_time = 2 ** attempt
                        logger.warning(f"Server error, retrying in {wait_time}s...")
                        await asyncio.sleep(wait_time)
                        continue
                raise
            except Exception as e:
                if attempt < self.config.max_retries - 1:
                    logger.warning(f"Request failed, retrying: {e}")
                    await asyncio.sleep(1)
                    continue
                raise
        
        raise Exception("Max retries exceeded")
    
    async def chat_stream(self, messages: List[MiMoMessage],
                          model: Optional[MiMoModel] = None,
                          temperature: float = 0.7) -> AsyncIterator[str]:
        """
        Stream a chat response.
        
        Args:
            messages: List of messages
            model: Optional model override
            temperature: Sampling temperature
            
        Yields:
            Chunks of the response
        """
        await self._ensure_client()
        await self._rate_limit()
        
        model_name = (model or self.config.model).value
        
        request_data = {
            "model": model_name,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
            "stream": True
        }
        
        async with self._client.stream(
            "POST",
            "/chat/completions",
            json=request_data
        ) as response:
            response.raise_for_status()
            
            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    data_str = line[6:]
                    
                    if data_str == "[DONE]":
                        break
                    
                    try:
                        data = json.loads(data_str)
                        delta = data["choices"][0].get("delta", {})
                        
                        if "content" in delta:
                            yield delta["content"]
                    except json.JSONDecodeError:
                        continue
    
    async def analyze_model(self, model_info: Dict[str, Any]) -> MiMoResponse:
        """
        Analyze a 3D model using MiMo.
        
        Args:
            model_info: Model information dictionary
            
        Returns:
            MiMoResponse with analysis
        """
        system_prompt = """You are an expert 3D model analyzer for game modding.
Analyze the provided model information and provide:
1. Model compatibility assessment
2. Potential issues and solutions
3. Recommended modifications
4. Bone mapping suggestions if applicable

Be specific and technical in your analysis."""
        
        user_message = f"""Analyze this 3D model:

Name: {model_info.get('name', 'Unknown')}
Format: {model_info.get('format', 'Unknown')}
Vertices: {model_info.get('vertex_count', 0)}
Triangles: {model_info.get('triangle_count', 0)}
Bones: {model_info.get('bone_count', 0)}
Bounds: {model_info.get('bounds', 'Unknown')}

Provide a detailed analysis for game modding compatibility."""
        
        messages = [
            MiMoMessage(role="system", content=system_prompt),
            MiMoMessage(role="user", content=user_message)
        ]
        
        return await self.chat_completion(messages, temperature=0.3)
    
    async def suggest_bone_mapping(self, source_skeleton: Dict[str, Any],
                                   target_skeleton: Dict[str, Any]) -> MiMoResponse:
        """
        Get bone mapping suggestions from MiMo.
        
        Args:
            source_skeleton: Source skeleton information
            target_skeleton: Target skeleton information
            
        Returns:
            MiMoResponse with bone mapping suggestions
        """
        system_prompt = """You are an expert in skeleton retargeting for game modding.
Given two skeleton structures, suggest the best bone mapping between them.
Consider:
1. Bone naming conventions
2. Hierarchy structure
3. Common naming patterns (UE4, Unity, VRM)
4. IK chain preservation

Provide a JSON mapping with confidence scores."""
        
        user_message = f"""Map bones between these skeletons:

Source Skeleton ({source_skeleton.get('name', 'Unknown')}):
{json.dumps(source_skeleton.get('bones', []), indent=2)}

Target Skeleton ({target_skeleton.get('name', 'Unknown')}):
{json.dumps(target_skeleton.get('bones', []), indent=2)}

Provide a bone mapping with confidence scores (0.0-1.0)."""
        
        messages = [
            MiMoMessage(role="system", content=system_prompt),
            MiMoMessage(role="user", content=user_message)
        ]
        
        return await self.chat_completion(messages, temperature=0.2)
    
    async def check_quality(self, mod_info: Dict[str, Any]) -> MiMoResponse:
        """
        Check mod quality using MiMo.
        
        Args:
            mod_info: Mod information dictionary
            
        Returns:
            MiMoResponse with quality assessment
        """
        system_prompt = """You are a quality assurance expert for game mods.
Analyze the provided mod information and check for:
1. Technical issues (missing files, format errors)
2. Compatibility issues (version mismatch, missing dependencies)
3. Performance concerns (high poly count, large textures)
4. Best practices violations

Provide a detailed quality report with severity levels."""
        
        user_message = f"""Check quality for this mod:

Game: {mod_info.get('game', 'Unknown')}
Files: {len(mod_info.get('files', []))} files
Total Size: {mod_info.get('total_size_mb', 0):.1f} MB

File List:
{chr(10).join(mod_info.get('files', [])[:50])}

Provide a quality assessment report."""
        
        messages = [
            MiMoMessage(role="system", content=system_prompt),
            MiMoMessage(role="user", content=user_message)
        ]
        
        return await self.chat_completion(messages, temperature=0.3)
    
    async def _rate_limit(self):
        """Apply rate limiting."""
        current_time = time.time()
        
        # Check RPM limit
        if current_time - self._last_request_time < 60.0 / self.config.rate_limit_rpm:
            wait_time = 60.0 / self.config.rate_limit_rpm - (current_time - self._last_request_time)
            await asyncio.sleep(wait_time)
        
        self._last_request_time = time.time()
        self._request_count += 1
    
    @property
    def total_tokens(self) -> int:
        """Get total tokens used."""
        return self._token_count
    
    @property
    def request_count(self) -> int:
        """Get total requests made."""
        return self._request_count
