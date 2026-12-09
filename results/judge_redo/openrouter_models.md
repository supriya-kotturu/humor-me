# OpenRouter judge models

| Judge | Model id | Provider | Quantization | Logprobs | $ per 1M prompt tokens | $ per 1M output tokens |
|---|---|---|---|---|---|---|
| llama70 | meta-llama/llama-3.3-70b-instruct | DeepInfra | fp8 | no | 0.10 | 0.32 |
| llama70 | meta-llama/llama-3.3-70b-instruct | AkashML | fp8 | yes | 0.20 | 0.52 |
| llama70 | meta-llama/llama-3.3-70b-instruct | Parasail | fp8 | yes | 0.22 | 0.50 |
| llama70 | meta-llama/llama-3.3-70b-instruct | Cloudflare | fp8 | yes | 0.29 | 2.25 |
| llama70 | meta-llama/llama-3.3-70b-instruct | Groq | unknown | no | 0.59 | 0.79 |
| llama70 | meta-llama/llama-3.3-70b-instruct | CoreWeave | fp16 | yes | 0.71 | 0.71 |
| llama70 | meta-llama/llama-3.3-70b-instruct | Amazon Bedrock | unknown | no | 0.72 | 0.72 |
| qwen72 | qwen/qwen-2.5-72b-instruct | DeepInfra | fp8 | no | 0.29 | 0.32 |
| qwen72 | qwen/qwen-2.5-72b-instruct | DeepInfra | fp8 | no | 0.36 | 0.40 |
| qn80 | qwen/qwen3-next-80b-a3b-instruct | DeepInfra | fp8 | no | 0.07 | 0.88 |
| qn80 | qwen/qwen3-next-80b-a3b-instruct | DeepInfra | fp8 | no | 0.09 | 1.10 |
| qn80 | qwen/qwen3-next-80b-a3b-instruct | Parasail | fp8 | yes | 0.10 | 1.10 |
| qn80 | qwen/qwen3-next-80b-a3b-instruct | DeepInfra | fp8 | no | 0.14 | 1.65 |
