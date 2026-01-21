# LLM APIs - The Real Guide

<div align="center">

**No hype. No benchmarks nobody cares about. Just what works.**

![Models](https://img.shields.io/badge/Models-25+-blue?style=for-the-badge)
![Providers](https://img.shields.io/badge/Providers-12+-green?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Production%20Tested-brightgreen?style=for-the-badge)

</div>

---

This is the guide I wish existed when I started building with LLMs. Real pricing, real use cases, real code.

**What's in here:**
- Every major LLM API with actual pricing
- When to use what model (and when not to)
- Code examples that work
- The cheap alternatives nobody talks about
- Self-hosting options

---

## Table of Contents

- [Quick Comparison](#quick-comparison)
- [OpenAI](#openai)
- [Anthropic (Claude)](#anthropic-claude)
- [Google (Gemini)](#google-gemini)
- [OpenRouter](#openrouter)
- [Groq](#groq)
- [Together AI](#together-ai)
- [Fireworks AI](#fireworks-ai)
- [Mistral](#mistral)
- [Cohere](#cohere)
- [Local / Self-Hosted](#local--self-hosted)
- [Embedding APIs](#embedding-apis)
- [When to Use What](#when-to-use-what)
- [Cost Optimization](#cost-optimization)

---

## Quick Comparison

### Top Models by Use Case (2025)

| Use Case | Best Model | Runner Up | Budget Pick |
|----------|-----------|-----------|-------------|
| **Complex reasoning** | Claude Opus 4 | GPT-4o | DeepSeek V3 |
| **Fast tasks** | Claude Haiku | GPT-4o-mini | Llama 3.3 70B |
| **Coding** | Claude Sonnet 4 | GPT-4o | DeepSeek Coder |
| **Long context** | Gemini 1.5 Pro | Claude 3.5 | GPT-4o |
| **Cheap & good** | DeepSeek V3 | Llama 3.3 70B | Mixtral |
| **Vision** | GPT-4o | Claude 3.5 | Gemini |
| **Structured output** | GPT-4o | Claude 3.5 | Any w/ instructor |

### Pricing (per 1M tokens, Jan 2025)

| Model | Input | Output | Context |
|-------|-------|--------|---------|
| **GPT-4o** | $2.50 | $10.00 | 128k |
| **GPT-4o-mini** | $0.15 | $0.60 | 128k |
| **Claude Opus 4** | $15.00 | $75.00 | 200k |
| **Claude Sonnet 4** | $3.00 | $15.00 | 200k |
| **Claude Haiku 3.5** | $0.80 | $4.00 | 200k |
| **Gemini 1.5 Pro** | $1.25 | $5.00 | 2M |
| **Gemini 1.5 Flash** | $0.075 | $0.30 | 1M |
| **DeepSeek V3** | $0.27 | $1.10 | 64k |
| **Llama 3.3 70B** | $0.50-0.80 | $0.50-0.80 | 128k |
| **Mixtral 8x22B** | $0.60 | $0.60 | 64k |

---

## OpenAI

### Models

| Model | Best For | Context |
|-------|----------|---------|
| gpt-4o | General purpose, vision | 128k |
| gpt-4o-mini | Fast, cheap tasks | 128k |
| gpt-4-turbo | Legacy (use gpt-4o instead) | 128k |
| o1 | Complex reasoning, math | 200k |
| o1-mini | Cheaper reasoning | 128k |

### Basic Usage

```python
from openai import OpenAI

client = OpenAI(api_key="YOUR_API_KEY")

# Simple completion
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Explain quantum computing in one paragraph."}
    ]
)
print(response.choices[0].message.content)

# With streaming
stream = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Write a haiku about coding"}],
    stream=True
)
for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="")
```

### Vision

```python
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What's in this image?"},
                {
                    "type": "image_url",
                    "image_url": {"url": "https://example.com/image.jpg"}
                }
            ]
        }
    ]
)
```

### Function Calling

```python
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather in a location",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "City name"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
                },
                "required": ["location"]
            }
        }
    }
]

response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "What's the weather in Tokyo?"}],
    tools=tools,
    tool_choice="auto"
)

# Check if model wants to call a function
if response.choices[0].message.tool_calls:
    tool_call = response.choices[0].message.tool_calls[0]
    print(tool_call.function.name)
    print(tool_call.function.arguments)
```

### Structured Output (JSON Mode)

```python
from pydantic import BaseModel

class Person(BaseModel):
    name: str
    age: int
    city: str

response = client.beta.chat.completions.parse(
    model="gpt-4o",
    messages=[
        {"role": "user", "content": "Extract: John is 30 years old and lives in NYC"}
    ],
    response_format=Person
)
person = response.choices[0].message.parsed
print(person.name, person.age, person.city)
```

---

## Anthropic (Claude)

### Models

| Model | Best For | Context |
|-------|----------|---------|
| claude-opus-4-20250514 | Hardest problems, research | 200k |
| claude-sonnet-4-20250514 | Coding, general tasks | 200k |
| claude-3-5-haiku-20241022 | Fast, cheap | 200k |

### Basic Usage

```python
import anthropic

client = anthropic.Anthropic(api_key="YOUR_API_KEY")

# Simple completion
response = client.messages.create(
    model="claude-sonnet-4-20250514",
    max_tokens=1024,
    messages=[
        {"role": "user", "content": "Explain quantum computing in one paragraph."}
    ]
)
print(response.content[0].text)

# With system prompt
response = client.messages.create(
    model="claude-sonnet-4-20250514",
    max_tokens=1024,
    system="You are a Python expert. Always include code examples.",
    messages=[
        {"role": "user", "content": "How do I read a CSV file?"}
    ]
)

# Streaming
with client.messages.stream(
    model="claude-sonnet-4-20250514",
    max_tokens=1024,
    messages=[{"role": "user", "content": "Write a story"}]
) as stream:
    for text in stream.text_stream:
        print(text, end="")
```

### Vision

```python
import base64

# From URL
response = client.messages.create(
    model="claude-sonnet-4-20250514",
    max_tokens=1024,
    messages=[
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "url",
                        "url": "https://example.com/image.jpg"
                    }
                },
                {"type": "text", "text": "What's in this image?"}
            ]
        }
    ]
)

# From base64
with open("image.png", "rb") as f:
    image_data = base64.standard_b64encode(f.read()).decode("utf-8")

response = client.messages.create(
    model="claude-sonnet-4-20250514",
    max_tokens=1024,
    messages=[
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": image_data
                    }
                },
                {"type": "text", "text": "Describe this image"}
            ]
        }
    ]
)
```

### Tool Use

```python
response = client.messages.create(
    model="claude-sonnet-4-20250514",
    max_tokens=1024,
    tools=[
        {
            "name": "get_weather",
            "description": "Get current weather for a location",
            "input_schema": {
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "City name"}
                },
                "required": ["location"]
            }
        }
    ],
    messages=[{"role": "user", "content": "What's the weather in Tokyo?"}]
)

# Check for tool use
for block in response.content:
    if block.type == "tool_use":
        print(f"Tool: {block.name}")
        print(f"Input: {block.input}")
```

---

## Google (Gemini)

### Models

| Model | Best For | Context |
|-------|----------|---------|
| gemini-1.5-pro | Long context, complex tasks | 2M |
| gemini-1.5-flash | Fast, cheap | 1M |
| gemini-2.0-flash-exp | Latest experimental | 1M |

### Basic Usage

```python
import google.generativeai as genai

genai.configure(api_key="YOUR_API_KEY")

model = genai.GenerativeModel("gemini-1.5-pro")

# Simple generation
response = model.generate_content("Explain quantum computing")
print(response.text)

# Chat
chat = model.start_chat()
response = chat.send_message("Hello!")
print(response.text)
response = chat.send_message("What did I just say?")
print(response.text)

# With image
import PIL.Image
img = PIL.Image.open("image.jpg")
response = model.generate_content(["What's in this image?", img])
```

### Long Context (2M tokens)

```python
# Gemini shines with massive context
model = genai.GenerativeModel("gemini-1.5-pro")

# Upload large file
file = genai.upload_file("large_document.pdf")

response = model.generate_content([
    "Summarize this entire document:",
    file
])
```

---

## OpenRouter

**Best for:** Access to many models through one API, fallbacks, cost comparison.

### Setup

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key="YOUR_OPENROUTER_KEY"
)

# Use any model
response = client.chat.completions.create(
    model="anthropic/claude-sonnet-4",  # or any other model
    messages=[{"role": "user", "content": "Hello!"}]
)

# Some popular models on OpenRouter:
# anthropic/claude-sonnet-4
# anthropic/claude-3-5-haiku
# openai/gpt-4o
# google/gemini-pro-1.5
# deepseek/deepseek-chat
# meta-llama/llama-3.3-70b-instruct
# mistralai/mixtral-8x22b-instruct
```

### Why OpenRouter?

1. **One API key** for 100+ models
2. **Automatic fallbacks** if a provider is down
3. **Often cheaper** than direct API access
4. **Free models** available for testing

---

## Groq

**Best for:** Insanely fast inference. Seriously fast.

### Setup

```python
from groq import Groq

client = Groq(api_key="YOUR_GROQ_KEY")

response = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(response.choices[0].message.content)

# Available models:
# llama-3.3-70b-versatile
# llama-3.1-8b-instant
# mixtral-8x7b-32768
# gemma2-9b-it
```

### Speed Comparison

| Provider | Tokens/sec (approx) |
|----------|---------------------|
| OpenAI GPT-4o | 50-100 |
| Anthropic Claude | 50-80 |
| **Groq Llama 70B** | **300-500** |
| Groq Llama 8B | 500-800 |

**Pricing:** Free tier available, then ~$0.05-0.10/1M tokens

---

## Together AI

**Best for:** Open source models, fine-tuning, good pricing.

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://api.together.xyz/v1",
    api_key="YOUR_TOGETHER_KEY"
)

response = client.chat.completions.create(
    model="meta-llama/Llama-3.3-70B-Instruct-Turbo",
    messages=[{"role": "user", "content": "Hello!"}]
)

# Popular models:
# meta-llama/Llama-3.3-70B-Instruct-Turbo
# mistralai/Mixtral-8x22B-Instruct-v0.1
# deepseek-ai/DeepSeek-V3
# Qwen/Qwen2.5-72B-Instruct-Turbo
```

---

## Fireworks AI

**Best for:** Fast inference, function calling, JSON mode.

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://api.fireworks.ai/inference/v1",
    api_key="YOUR_FIREWORKS_KEY"
)

response = client.chat.completions.create(
    model="accounts/fireworks/models/llama-v3p3-70b-instruct",
    messages=[{"role": "user", "content": "Hello!"}]
)
```

---

## Mistral

**Best for:** European hosting, efficient models, good price/performance.

```python
from mistralai import Mistral

client = Mistral(api_key="YOUR_MISTRAL_KEY")

response = client.chat.complete(
    model="mistral-large-latest",
    messages=[{"role": "user", "content": "Hello!"}]
)
print(response.choices[0].message.content)

# Models:
# mistral-large-latest - Best quality
# mistral-small-latest - Fast, cheap
# codestral-latest - Coding specialist
# mistral-embed - Embeddings
```

---

## Cohere

**Best for:** RAG, embeddings, enterprise search.

```python
import cohere

co = cohere.Client(api_key="YOUR_COHERE_KEY")

# Chat
response = co.chat(
    model="command-r-plus",
    message="Hello!"
)
print(response.text)

# Embeddings (what Cohere is really good at)
response = co.embed(
    texts=["Hello world", "Goodbye world"],
    model="embed-english-v3.0",
    input_type="search_document"
)
print(response.embeddings)

# Rerank (killer feature for RAG)
results = co.rerank(
    model="rerank-english-v3.0",
    query="What is the capital of France?",
    documents=[
        "Paris is the capital of France.",
        "London is the capital of England.",
        "Berlin is the capital of Germany."
    ]
)
```

---

## Local / Self-Hosted

### Ollama (Easiest)

```bash
# Install
curl -fsSL https://ollama.com/install.sh | sh

# Pull a model
ollama pull llama3.3

# Run
ollama run llama3.3
```

```python
# Use with OpenAI client
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"  # Required but not used
)

response = client.chat.completions.create(
    model="llama3.3",
    messages=[{"role": "user", "content": "Hello!"}]
)
```

### LM Studio

GUI for running models locally. Download, click, run.

### vLLM (Production)

```bash
pip install vllm

# Serve a model
python -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Meta-Llama-3.1-8B-Instruct
```

### LocalAI

Docker-based, runs any GGUF model.

```bash
docker run -p 8080:8080 -v $PWD/models:/models \
    localai/localai:latest-cpu
```

---

## Embedding APIs

### Comparison

| Provider | Model | Dimensions | Price/1M tokens |
|----------|-------|------------|-----------------|
| OpenAI | text-embedding-3-small | 1536 | $0.02 |
| OpenAI | text-embedding-3-large | 3072 | $0.13 |
| Cohere | embed-english-v3.0 | 1024 | $0.10 |
| Voyage | voyage-3 | 1024 | $0.06 |
| Google | text-embedding-004 | 768 | Free (limits) |
| Local | nomic-embed-text | 768 | Free |

### OpenAI Embeddings

```python
from openai import OpenAI

client = OpenAI()

response = client.embeddings.create(
    model="text-embedding-3-small",
    input=["Hello world", "Goodbye world"]
)

embeddings = [e.embedding for e in response.data]
```

### Cohere Embeddings

```python
import cohere

co = cohere.Client()

response = co.embed(
    texts=["Hello world"],
    model="embed-english-v3.0",
    input_type="search_document"  # or "search_query"
)
```

### Local Embeddings (Free)

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("nomic-ai/nomic-embed-text-v1.5")
embeddings = model.encode(["Hello world", "Goodbye world"])
```

---

## When to Use What

### By Task

| Task | Model | Why |
|------|-------|-----|
| **Chat/Assistant** | Claude Sonnet 4 or GPT-4o | Best balance |
| **Coding** | Claude Sonnet 4 | Best at code |
| **Math/Reasoning** | o1 or Claude Opus | Complex logic |
| **Writing** | Claude 3.5 | Most natural |
| **Summarization** | GPT-4o-mini or Gemini Flash | Cheap, fast |
| **Long docs** | Gemini 1.5 Pro | 2M context |
| **Real-time** | Groq | Speed |
| **Budget** | DeepSeek V3 | Cheap + good |
| **Private/Local** | Llama 3.3 70B | No data leaves |
| **RAG** | Cohere | Best reranking |

### By Budget

| Budget | Strategy |
|--------|----------|
| **$0** | Groq free tier, Gemini free tier, Ollama local |
| **<$20/mo** | GPT-4o-mini, Claude Haiku, DeepSeek |
| **<$100/mo** | GPT-4o, Claude Sonnet for important tasks |
| **Enterprise** | Whatever works best, cost doesn't matter |

---

## Cost Optimization

### 1. Use the Right Model

Don't use GPT-4o for tasks GPT-4o-mini can handle.

```python
def get_model_for_task(task_type):
    if task_type == "simple":
        return "gpt-4o-mini"  # $0.15/1M input
    elif task_type == "complex":
        return "gpt-4o"       # $2.50/1M input
    elif task_type == "coding":
        return "claude-sonnet-4"
```

### 2. Prompt Caching (Anthropic)

```python
# First request caches the system prompt
response = client.messages.create(
    model="claude-sonnet-4-20250514",
    max_tokens=1024,
    system=[
        {
            "type": "text",
            "text": "Very long system prompt...",
            "cache_control": {"type": "ephemeral"}
        }
    ],
    messages=[{"role": "user", "content": "Hello!"}]
)
# Subsequent requests with same system prompt are 90% cheaper
```

### 3. Batch API (OpenAI)

50% discount for async processing.

```python
# Create batch file
batch_requests = [
    {"custom_id": "req-1", "method": "POST", "url": "/v1/chat/completions",
     "body": {"model": "gpt-4o", "messages": [{"role": "user", "content": "Hello"}]}}
]

# Upload and process
batch = client.batches.create(
    input_file_id=file_id,
    endpoint="/v1/chat/completions",
    completion_window="24h"
)
```

### 4. Structured Output

Reduce token usage by getting exactly what you need.

```python
class Answer(BaseModel):
    answer: str
    confidence: float

# Instead of: "Give me the answer and how confident you are..."
# Just get structured data
```

---

## Want to Build Real AI Products?

Join **The Agentic Advantage** - I'll show you how to build production AI systems that actually work and make money.

[Join The Agentic Advantage](https://www.skool.com/ai-elite-9507/about?ref=67521860944147018da6145e3db6e51c)

---

## Contributing

Found something outdated? Pricing changed? Open a PR.

---

## License

MIT - Build cool shit.
