"""openevolve-run, but with streamed LLM responses.

Perun's network silently drops HTTPS connections that carry no bytes for
about a minute. OpenEvolve 0.4.1 hard-codes ``stream=False``, so any answer
that takes longer than that (most qwen4-max diffs) hangs until the timeout.
Checked 2026-11-24: the same 76 s request returned on the laptop and hung on
both login01 and cn27.

Streaming keeps tokens (including reasoning tokens) flowing, so the
connection never goes idle. The returned text and usage logging are the same
as upstream ``OpenAILLM._call_api``.

Usage: same arguments as ``openevolve-run``.
"""

import logging
import sys

from openevolve import cli
from openevolve.llm.openai import OpenAILLM

logger = logging.getLogger("openevolve.llm.openai")


async def _call_api_streaming(self, params):
    if self.client is None:
        raise RuntimeError("OpenAI client is not initialized (manual_mode enabled?)")

    stream = await self.client.chat.completions.create(
        **params, stream=True, stream_options={"include_usage": True}
    )
    parts = []
    usage = None
    async for chunk in stream:
        if getattr(chunk, "usage", None) is not None:
            usage = chunk.usage
        for choice in chunk.choices or ():
            text = getattr(choice.delta, "content", None)
            if text:
                parts.append(text)
    content = "".join(parts)
    logger.debug(f"API parameters: {params}")
    logger.debug(f"API response: {content}")

    if usage is not None:
        prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
        completion_tokens = getattr(usage, "completion_tokens", 0) or 0
        total_tokens = getattr(usage, "total_tokens", 0) or (prompt_tokens + completion_tokens)
        self.last_usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "model": str(self.model),
        }
        logger.info(
            f"LLM Token Usage ({self.model}): prompt_tokens={prompt_tokens}, "
            f"completion_tokens={completion_tokens}, total_tokens={total_tokens}"
        )
    else:
        self.last_usage = None
        logger.info(f"LLM Token Usage ({self.model}): usage info not returned by API")
    return content


OpenAILLM._call_api = _call_api_streaming

if __name__ == "__main__":
    sys.exit(cli.main())
