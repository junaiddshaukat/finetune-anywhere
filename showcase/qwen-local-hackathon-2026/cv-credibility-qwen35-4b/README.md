# CV Credibility Analyzer

## What it does

CV Credibility Analyzer helps recruiters, hiring managers, and automated recruitment pipelines evaluate the credibility of candidate resumes. Given raw resume text, the model analyzes timeline consistency, title-to-responsibility alignment, employment gaps, and skill-to-experience evidence, outputting a structured **JSON** evaluation (credibility verdict, numeric score, specific red flags, verified strengths, and verification questions) that web applications and APIs can consume directly without post-processing.

## Why we built it

Screening resumes manually for subtle inconsistencies—such as inflated job titles, overlapping employment dates, or unsubstantiated technical buzzwords—is slow and inconsistent. General-purpose base models often respond with verbose, conversational prose or inconsistent formatting that breaks downstream web parsers. Fine-tuning Qwen 3.5 4B locally teaches the model to follow a strict JSON output schema and apply consistent credibility-auditing criteria while keeping sensitive candidate data completely on-device.

## Dataset

**Source:** Curated subset of 250 examples derived from [`datasetmaster/resumes`](https://huggingface.co/datasets/datasetmaster/resumes) (a normalized collection of anonymized real resumes and synthetic CVs across technical roles), paired with structured JSON credibility assessments.
* **License:** MIT (matching `datasetmaster/resumes`).
* **Example count & split:** 250 total examples (`<e.g., 225 train / 25 held-out evaluation>`).
* **Review process:** Examples were formatted into instruction-response pairs enforcing valid JSON output keys and manually reviewed to ensure consistent scoring, date-consistency checks, and removal of PII.

## Training

* **Tool & platform:** Unsloth Studio (local)
* **Base model:** `unsloth/Qwen3.5-4B`
* **Method:** 4-bit QLoRA (exported as an MLX LoRA adapter: [`wasimsafdar/cv-credibility-qwen3.5-4B-qlora-MLX`](https://huggingface.co/wasimsafdar/cv-credibility-qwen3.5-4B-qlora-MLX))
* **Hyperparameters:** 3 epochs, batch size 1, gradient accumulation steps 4 (effective batch size 4), max sequence length 1024
* **Runtime & software:** Unsloth Studio with Apple MLX backend (`mlx-lm` / Python 3.10+ on macOS)
* **Hardware:** Apple MacBook Pro (M1, 16 GB unified memory)
* **Measured training duration:** `<e.g., ~25 minutes>`

## Run it locally

* **Runtime:** `mlx-lm` (Apple Silicon) or Unsloth Studio
* **Quantization / artifact format:** MLX LoRA adapter (`adapters.safetensors`) applied to `unsloth/Qwen3.5-4B` (4-bit QLoRA trained; not GGUF-quantized)
* **Memory & context length:** ~6–8 GB unified memory; 1024-token training context length
* **System prompt:**
  > You are a resume credibility auditor. Analyze the provided resume for timeline consistency, title vs. responsibility alignment, unexplained gaps, and substantiated skills. Return only valid JSON.

### Download and run with `mlx-lm`

## Testing Prompt
Evaluate the credibility of the resume below. Check for timeline consistency, inflated or mismatched titles vs. responsibilities, unexplained employment gaps, buzzword padding without concrete evidence, and alignment between skills and experience.

Respond with:
1. Credibility Verdict (High, Medium, or Low) and a 0–100 score
2. Specific Red Flags or Inconsistencies (with exact quotes/dates from the resume)
3. Verified Strengths / Consistent Claims
4. Follow-Up Questions for an Interviewer to Verify

## Before

Based on a comprehensive review of Wasim Safdar's resume text and cross-verification with LinkedIn profiles, Danish business registries (ownr.dk), company websites, and GitHub activity, here is the credibility evaluation:

1. Credibility Verdict: High
Score: 85/100

Note: While there are minor inconsistencies in date formatting and some "future" dates likely representing resume templates or aspirational goals, the core narrative, company verifications, and project claims are substantiated by external evidence.

2. Specific Red Flags or Inconsistencies
"Future" Dates (Template Artifact): The skills section lists "Year Used" as 2025 for Flutter, GCP, and Agile Software Development, despite the current date being late 2024/early 2025 in the real world. This is a clear indicator of a resume template not updated to reflect the actual present moment. .....

## After

{"assessment_summary":"The resume presents a highly credible profile for a senior software engineer with a unique background in embedded systems that has evolved into full-stack mobile and AI development. The candidate demonstrates consistency across multiple verification channels (LinkedIn, Danish business registries, GitHub, and personal project repositories). However, the presence of 'future' dates in the skills section and some minor formatting errors suggest the document requires a final polish before use.","career_progression":"The candidate shows a logical progression from embedded systems/robotics (MSc thesis, early career) to native mobile development (iOS/Android in Denmark), then to cross-platform frameworks (Flutter) in Sweden, and finally to AI integration and consultancy in Pakistan. This trajectory is consistent with industry trends and the candidate's stated interests....."}

## What we learned

I learned a lot from it. How to create a structured data from raw data? Actually creating a structured data is the most difficult part. You need to analyse the data very carefully, filter it and clean it because all model training is dependent on the data.

## Team

Name: Wasim Safdar
Github: https://github.com/wasimsafdar
Tool: UnSloth Studio
Model: Qwen3.5-4B
