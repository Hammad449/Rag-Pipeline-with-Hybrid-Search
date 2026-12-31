"""Print the models your API key can use (run this if LLM_MODEL gives a 404)."""

from openai import OpenAI

from grounded_rag.generation.llm import LLMConfig

cfg = LLMConfig.from_env()
client = OpenAI(api_key=cfg.api_key, base_url=cfg.base_url)
names = sorted(m.id.removeprefix("models/") for m in client.models.list())
print("\n".join(n for n in names if "embedding" not in n and "image" not in n))
print(f"\nCurrently configured: {cfg.model}")
