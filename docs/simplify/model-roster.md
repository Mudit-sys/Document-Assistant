# Model Roster Probe (2026-12-19)

Discovery was run against `ap-south-1` (Mumbai). The AWS IAM user could list
foundation models and inference profiles, but could not call Cost Explorer
(`ce:GetCostAndUsage`) or Budgets (`budgets:ViewBudget`), so credits and
existing budget alerts could not be verified. Only tiny smoke requests were
sent. No charge notification was observed. The `ap-south-2` list request
failed with `UnrecognizedClientException` (token invalid in that region).

## Available India inference profiles (relevant)

`in.moonshotai.kimi-k3.1`, `in.anthropic.claude-haiku-4-5-20251001-v1:0`,
`in.anthropic.claude-sonnet-5`, `in.anthropic.claude-opus-5`,
`in.openai.gpt-5.6-terra`, `in.openai.gpt-5.6-luna`,
`apac.amazon.nova-micro-v1:0`, `apac.amazon.nova-lite-v1:0`,
`apac.amazon.nova-pro-v1:0`. The OpenCode provider also exposes
`amazon-bedrock/deepseek.v3.2` and `amazon-bedrock/kimi-k3.1`.

## Direct Bedrock smoke tests (ap-south-1, one short prompt)

| Model ID | Result | Latency | Note |
|---|---|---:|---|
| `qwen.qwen3-coder-30b-a3b-v1:0` | works | 706 ms | returned `ok` |
| `deepseek.v3.2` | works | 868 ms | returned `ok` |
| `minimax.minimax-m2.1` | works | 963 ms | returned valid response body |
| `zai.glm-4.7-flash` | works | 811 ms | returned `ok` |
| `openai.gpt-oss-120b-1:0` | works | 791 ms | returned valid response body |
| `apac.amazon.nova-micro-v1:0` | works | 1045 ms | returned `Ok` |
| `apac.amazon.nova-2-lite-v1:0` | failed | 691 ms | AWS CLI exit 254; not used |
| `in.moonshotai.kimi-k3.1` | failed direct CLI | 743 ms | AWS CLI exit 254; OpenCode's configured Kimi reviewer remains the review path |

DeepSeek V3.2 and Qwen3 Coder 30B are the strongest verified non-Claude
coding candidates. OpenCode's free DeepSeek V4.1 Flash is retained for
mechanical work; Bedrock DeepSeek V3.2 is used for logic-heavy tasks.
