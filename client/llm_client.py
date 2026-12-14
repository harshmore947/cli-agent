import asyncio
from typing import Any, AsyncGenerator

from openai import APIConnectionError, APIError, AsyncOpenAI, RateLimitError

from client.response import EventType, StreamEvent, TextDelta, TokenUsage


class LLMClient:
    def __init__(self) -> None:
        self._client: AsyncOpenAI | None = None
        self._max_retries: int = 3

    # Client Connection Establish Function
    def get_client(self) -> AsyncOpenAI:
        # if the client i none or client was established but the dependenciy was closed
        if self._client is None:
            self._client = AsyncOpenAI(
                base_url="http://localhost:20128",
                api_key="sk-09b9908b20eee01f-ba6743-6b181f96",
            )
        return self._client

    # Client Close Function
    async def close(self) -> None:
        if self._client:
            await self._client.close()
            self._client = None

    # Parameters messages are all the messages where they can see the all of the past messsages of the user
    # 01 chat completion
    async def chat_completion(
        self, message: list[dict[str, Any]], stream: bool = True
    ) -> AsyncGenerator[StreamEvent, None]:
        client = self.get_client()

        kwargs = {"model": "claude", "messages": message, "stream": stream}

        for attempt in range(self._max_retries + 1):
            try:
                # Stream response Type selection
                if stream:
                    async for event in self._stream_response(client, kwargs):
                        yield event
                else:
                    event = await self._non_stream_response(client, kwargs)
                    yield event

            except RateLimitError as e:
                if attempt < self._max_retries:
                    # attemp -> failed
                    # 1s -> failed 2s -> failed 4 -> failed
                    wait_time = 2**attempt
                    await asyncio.sleep(wait_time)
                else:
                    yield StreamEvent(
                        type=EventType.ERROR, error=f"Rate Limit exceeded {e}"
                    )
                    return

            except APIConnectionError as e:
                if attempt < self._max_retries:
                    # attemp -> failed
                    # 1s -> failed 2s -> failed 4 -> failed
                    wait_time = 2**attempt
                    await asyncio.sleep(wait_time)
                else:
                    yield StreamEvent(
                        type=EventType.ERROR, error=f"Api Connection Error {e}"
                    )
                    return

            except APIError as e:
                yield StreamEvent(type=EventType.ERROR, error=f"Api Error {e}")
                return

        return

    async def _stream_response(
        self, client: AsyncOpenAI, kwargs: dict[str, Any]
    ) -> AsyncGenerator[StreamEvent, None]:
        response = await client.chat.completions.create(**kwargs)

        finished_reason: str | None = None
        usage: TokenUsage | None = None

        async for chunk in response:
            if hasattr(chunk, "usage") and chunk.usage:
                usage = TokenUsage(
                    prompt_tokens=chunk.usage.prompt_tokens,
                    completion_tokens=chunk.usage.completion_tokens,
                    total_tokens=chunk.usage.total_tokens,
                    cached_tokens=chunk.usage.prompt_tokens_details.cached_tokens,
                )
            if not chunk.choices:
                continue

            choice = chunk.choices[0]
            delta = choice.delta

            if choice.finish_reason:
                finished_reason = choice.finish_reason

            if delta.content:
                yield StreamEvent(
                    type=EventType.TEXT_DELTA, text_delta=TextDelta(delta.content)
                )

        yield StreamEvent(
            type=EventType.MESSAGE_COMPLETE,
            finished_reason=finished_reason,
            usage=usage,
        )

    async def _non_stream_response(
        self, client: AsyncOpenAI, kwargs: dict[str, Any]
    ) -> StreamEvent:

        response = await client.chat.completions.create(**kwargs)
        choice = response.choices[0]
        message = choice.message

        text_delta = None
        if message.content:
            text_delta = TextDelta(content=message.content)

        usage = None
        if response.usage:
            usage = TokenUsage(
                prompt_tokens=response.usage.prompt_tokens,
                completion_tokens=response.usage.completion_tokens,
                total_tokens=response.usage.total_tokens,
                cached_tokens=response.usage.prompt_tokens_details.cached_tokens,
            )

        return StreamEvent(
            type=EventType.MESSAGE_COMPLETE,
            text_delta=text_delta,
            finished_reason=choice.finish_reason,
            usage=usage,
        )
