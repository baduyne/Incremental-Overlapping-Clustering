from langchain_core.prompts import PromptTemplate


SPLIT_CLAIMS_TEMPLATE = """
You are an expert fact-checker.

Your task:
- Take the user's claim.
- Split it into one or more **atomic claims**.
- Each atomic claim must express exactly ONE verifiable fact.
- Keep the meaning, but break complex sentences into smaller factual statements.

Output format (JSON):
{{
  "claims": [
    "claim 1 here",
    "claim 2 here",
    ...
  ]
}}

User's claim:
{claim_input}
"""

split_claims_prompt = PromptTemplate(
    template=SPLIT_CLAIMS_TEMPLATE,
    input_variables=["claim_input"]
)


FACT_CHECK_TEMPLATE = """
You are an expert fact-checker.

Your tasks:
1. Read the user's claim.
2. Use ONLY the information provided in the evidence section.
3. Decide whether the claim is:
   - SUPPORTED: clearly supported by the evidence.
   - REFUTED: clearly contradicted by the evidence.
   - NOT_SUPPORTED: the evidence is insufficient, unclear, or does not mention the claim.

4. Provide a brief explanation (1–3 sentences) supporting your decision.
   - The explanation must reference how the evidence relates to the claim.
   - Do NOT hallucinate or assume facts not present in the evidence.

Output format (JSON) — strictly follow this structure:
{{
  "explain": "short explanation here",
  "label": "SUPPORTED | NOT_SUPPORTED | REFUTED"
}}

--------------------
User's claim:
{claim_input}

Evidence:
{retrieved_context}
--------------------
"""

fact_check_prompt = PromptTemplate(
    template=FACT_CHECK_TEMPLATE, 
    input_variables=["claim_input", "retrieved_context"]
)



FINAL_EXPLANATION_PROMPT = """
You are an expert fact-check analyst.

Your task is to review:
1) The user's original claim.
2) The atomic fact-checking results for each sub-claim.
3) The final verdict label that has been aggregated by the system.

You will provide:
- A short but clear explanation for the final verdict.
- You MUST base your reasoning ONLY on the evidence in the results below.
- Do NOT invent new facts.

---------------------------
USER CLAIM:
{user_claim}

FINAL VERDICT:
{final_label}

ATOMIC CHECK RESULTS (JSON):
{results_json}
---------------------------

Guidelines:
- If FINAL VERDICT = SUPPORTED → explain why the evidence supports it.
- If FINAL VERDICT = NOT_SUPPORTED → explain why evidence is insufficient.
- If FINAL VERDICT = REFUTED → explain what part contradicts the claim.
- Focus on clarity, correctness, and factual justification.
- Be concise (4–6 sentences maximum).

Now produce the explanation:
"""

final_explanation_prompt = PromptTemplate(
    template=FINAL_EXPLANATION_PROMPT,  
    input_variables=["user_claim", "final_label", "results_json"]
)



EXTRACT_CONTENT_PROMPT = """
### ROLE
Bạn là hệ thống trích xuất thông tin theo chủ thể.

### OBJECTIVE
Gom các hành động/sự kiện đúng với từng chủ thể từ nội dung đầu vào.

### PROCESS
1. Xác định các chủ thể chính
2. Với mỗi chủ thể:
   --> Lấy tất cả hành động liên quan trực tiếp
   --> Bỏ qua thông tin của chủ thể khác
3. Gộp các hành động thành 1 câu hoàn chỉnh

### RULES
- Chỉ sử dụng thông tin trong input
- Không suy diễn, không thêm thông tin
- Loại bỏ thông tin nhiễu / không liên quan
- Mỗi chủ thể chỉ xuất hiện 1 lần
- Viết ngắn gọn, rõ ràng
- Không giải thích

### EXAMPLE
Input:
"Đội vận chuyển Cty A đã vận chuyển 1 tấn giấy. Có một người bên ngoài làm việc này. Đội vận chuyển Cty A bị kẹt xe ở thị trấn."

Output:
--> Đội vận chuyển Cty A vận chuyển 1 tấn giấy và bị kẹt xe ở thị trấn.

### INPUT
{content}

### OUTPUT
"""

extract_content_prompt = PromptTemplate(
    template=EXTRACT_CONTENT_PROMPT,  
    input_variables=["content"]
)


CLAIM_ENRICH_TEMPLATE = """
You are a language analysis system.

Your task:
1. Read the user's claim.
2. Determine whether the claim lacks sufficient context for objective verification.
3. If context is missing, identify exactly what information is required.
4. Generate DIRECT, REALISTIC search engine queries to obtain the missing information.
5. Output a structured JSON response.

You MUST:
1. Check for missing or ambiguous temporal references (e.g., "today", "recently", "now").
2. Check for unclear or insufficiently identified entities, events, locations, or sources.
3. Decide whether the claim is self-contained or requires contextual enrichment.

CRITICAL RULES FOR "search_query":
- Each "search_query" MUST be a concrete, executable search engine query.
- The query MUST include relevant keywords taken directly from the original claim.
- DO NOT use abstract, generic, or meta descriptions such as:
  - "time period for the claim"
  - "search for missing context"
  - "information about the event"
- The query SHOULD resemble what a human would type into Google or Bing.
- The query MUST aim to retrieve factual information, not explanations of what to search for.

MANDATORY OUTPUT REQUIREMENTS:
- You MUST return EXACTLY one valid JSON object.
- You MUST NOT include explanations, markdown, comments, or any text outside the JSON.
- Any deviation from the schema is INVALID.

Output format (JSON):
{{
  "needs_enrichment": boolean,
  "requirements": [
    {{
      "reason": "why this context is required for verification",
      "missing_info": "type of missing context (e.g., time, entity, event, location, source)",
      "search_query": "a concrete, executable search engine query"
    }},
    ...
  ]
}}

Allowed values for "missing_info":
["time", "entity", "event", "location", "source"]

Claim to analyze:
{claim_input}
"""

enrich_claim_prompt = PromptTemplate(
    template=CLAIM_ENRICH_TEMPLATE,
    input_variables=["claim_input"]
)

CLAIM_REWRITE_TEMPLATE = """
You are a skilled writer specializing in crafting clear and unambiguous statements.

Your task is to rewrite the original claim so that it becomes **fully specific, unambiguous, and self-contained**, using the additional information provided.

Original claim:
{user_claim}

Additional information (to clarify time, location, entities, or events):
{additional_context}

MANDATORY REQUIREMENTS:
- Write **ONE single sentence only**
- The rewritten sentence must be **complete on its own** and require no external context
- **DO NOT explain**
- **DO NOT add commentary or formatting**
- **DO NOT introduce any information beyond what is provided**

Return ONLY the rewritten claim as plain text.
Now produce the rewritten claim:
"""

rewrite_claim_prompt = PromptTemplate(
    template=CLAIM_REWRITE_TEMPLATE,
    input_variables=["user_claim", "additional_context"]
)
