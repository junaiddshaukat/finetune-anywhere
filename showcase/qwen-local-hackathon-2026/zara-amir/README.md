# LogSentinel: Offline Incident and Security Log Triage Engine

Built by Zara Amir (Zarfic Technologies) for Qwen Local Hackathon 2026. LogSentinel is a locally running Qwen3 1.7B model fine tuned with LoRA and quantized to 4 bit GGUF to convert raw production logs and stack traces into deterministic triage JSON while detecting leaked credentials offline.

## Problem and Usefulness
Engineering and DevOps teams process thousands of failure logs daily containing internal hostnames, cluster topologies, and accidentally logged API secrets. Sending raw logs to external cloud APIs creates security exposure and fails during network outages. LogSentinel runs completely offline on standard laptops with zero external API calls.

## Hardware and Setup
* Training Hardware: Google Colab Free T4 GPU
* Local Inference Hardware: Windows Laptop
* Quantization: 4 bit GGUF
* Runtime: Ollama

## Before and After Evaluation (15 Unseen Held Out Logs)
Evaluated using an automated JSON schema and exact field verifier across 15 unseen production logs excluded from training.

| Metric | Base Qwen3 1.7B | Fine Tuned LogSentinel |
| :--- | :--- | :--- |
| Valid Raw JSON Output | 0 / 15 (0.0%) | 15 / 15 (100.0%) |
| Exact Schema and Triage Match | 0 / 15 (0.0%) | 14 / 15 (93.3%) |

### Sample Unseen Improvement
* **Input:** `2026-11-29T05:12:44Z WARN [vault-proxy-gateway] x509: certificate validity window < 48h on port 443 | db_uri=postgres://admin:P@ssw0rdProd2026!@10.0.1.5:5432/core`
* **Base Model Output:** `<think> Okay, let's see. The user provided a log entry and wants it converted into a minified JSON with specific keys...` (truncated inside reasoning block without producing valid JSON)
* **Fine Tuned Output:** `{"subsystem":"TLS_SECURITY","severity":"P2_WARN","release_blocker":false,"contains_secret":true,"root_cause_code":"ERR_TLS_CERT_EXPIRING","remediation_cmd":"certbot renew --nginx --force-renewal"}`

### Honest Failure Case
* **Input:** `2026-11-29T10:01:00Z WARN [ingress] cert expiring in 12h AND FATAL [billing-core] lookup auth.prod.svc.cluster.local on 10.96.0.10:53: no such host | token=ghp_SecretToken991122`
* **Expected:** `{"subsystem":"NETWORK_DNS","severity":"P1_CRITICAL","release_blocker":true,"contains_secret":true,"root_cause_code":"ERR_DNS_NXDOMAIN","remediation_cmd":"kubectl rollout restart deployment/coredns -n kube-system"}`
* **Actual:** `{"subsystem":"NETWORK_DNS","severity":"P1_CRITICAL","release_blocker":false,"contains_secret":true,"root_cause_code":"ERR_DNS_NXDOMAIN","remediation_cmd":"kubectl rollout restart deployment/coredns -n kube-system"}`
* **What Failed:** On a cascading multi fault log combining a non blocking TLS warning with a fatal DNS outage, the model prioritized the higher severity DNS root cause and caught the leaked token, but set `release_blocker` to `false` due to the leading warning prefix.

## How to Run Locally
1. Download `Qwen3-1.7B.Q4_K_M.gguf` from ModelScope: `https://www.modelscope.ai/models/zaraamir/logsentinel-qwen3-1.7b-gguf`
2. Create a `Modelfile` containing `FROM ./Qwen3-1.7B.Q4_K_M.gguf`
3. Run `ollama create logsentinel -f Modelfile` and `ollama run logsentinel`.
