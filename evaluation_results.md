# Self-RAG Agent — Evaluation Results

> Generated: 2026-05-09 13:46:10  
> University: **XYZ National University**  
> Agent: Self-RAG with LangGraph  

---

## Summary Table

| # | Test Name | Retrieval | Relevant Docs | Web Fallback | Retries | Elapsed (s) |
|---|-----------|-----------|---------------|--------------|---------|-------------|
| 1 | General query – no retrieval needed | ⛔ | 0 | ⛔ | 0 | 6.54 |
| 2 | University query – retrieval with relevant documents | ✅ | 1 | ⛔ | 0 | 6.82 |
| 3 | University query – web search fallback | ✅ | 0 | ✅ | 0 | 8.87 |
| 4 | Hallucination retry scenario | ✅ | 0 | ✅ | 3 | 40.88 |
| 5 | Creative / cross-department query | ✅ | 0 | ✅ | 0 | 6.94 |

---

## Test 1: General query – no retrieval needed

**Query:** `Hi! What is your name and what can you help me with?`

**Expected Behavior:**
> Query classified as 'general'. No retrieval triggered. Agent answers directly from its built-in knowledge.

### Routing Decisions
- Retrieval needed: `False`
- Retrieved docs: `0`
- Relevant docs: `0`
- Web results: `0`
- Retry count: `0`
- Elapsed: `6.54s`

### Execution Trace
```text
[decide_retrieval] Classifying query: 'Hi! What is your name and what can you help me with?'
[decide_retrieval] Decision → retrieval_needed=False (classification='general')
[generate_answer] Generating answer (attempt 1/3) …
[generate_answer] Answer generated (712 chars).
[hallucination_check] Verifying answer (retry_count=0) …
[hallucination_check] ✅ Answer is GROUNDED (general query) – routing to END.
```

### Final Answer
Hello! I am the XYZ National University Course Advisory Agent. I am here to help you with information regarding:
* Course offerings and descriptions
* Prerequisites and credit hours
* Academic policies and grading systems
* Fee structures
* Faculty directory and office locations

How can I assist you with your academic journey today?

---

## Test 2: University query – retrieval with relevant documents

**Query:** `What are the core CS courses and their credit hours?`

**Expected Behavior:**
> Query classified as 'university'. KB retrieval triggered. At least one relevant document found (score > 0.30). Answer generated from KB context.

### Routing Decisions
- Retrieval needed: `True`
- Retrieved docs: `5`
- Relevant docs: `1`
- Web results: `0`
- Retry count: `0`
- Elapsed: `6.82s`

### Execution Trace
```text
[decide_retrieval] Classifying query: 'What are the core CS courses and their credit hours?'
[decide_retrieval] Decision → retrieval_needed=True (classification='university')
[retrieve_documents] Querying KB for: 'What are the core CS courses and their credit hours?'
[retrieve_documents] Retrieved 5 documents from KB.
[grade_relevance] Grading 5 retrieved documents …
[grade_relevance]   Doc 1: score=0.3610 → RELEVANT. Preview: 'XYZ National University  Department of Computer Science — Course Catalog 2025–26    The Department of Computer Science o'
[grade_relevance]   Doc 2: score=0.3294 → IRRELEVANT. Preview: '8. Degree Requirements  BBA: 130 credit hours including a summer internship. BS Computer Science: 134 credit hours inclu'
[grade_relevance]   Doc 3: score=0.2447 < threshold → IRRELEVANT (fast-path).
[grade_relevance]   Doc 4: score=0.2203 < threshold → IRRELEVANT (fast-path).
[grade_relevance]   Doc 5: score=0.1662 < threshold → IRRELEVANT (fast-path).
[grade_relevance] 1/5 docs passed grading.
[generate_answer] Generating answer (attempt 1/3) …
[generate_answer] Answer generated (373 chars).
[hallucination_check] Verifying answer (retry_count=0) …
[hallucination_check] ✅ Answer is GROUNDED – routing to END.
```

### Final Answer
Based on the provided course catalog [Doc 1 | CS Catalog], the core CS courses and their credit hours are:
1. CS-101: Introduction to Programming (3 credits)
2. CS-102: Data Structures & Algorithms (3 credits)
3. CS-201: Object-Oriented Programming (3 credits)

These courses are foundational and have prerequisites, with CS-101 being a prerequisite for CS-102 and CS-201.

---

## Test 3: University query – web search fallback

**Query:** `What is the international ranking of XYZ National University?`

**Expected Behavior:**
> Query classified as 'university'. KB retrieval triggered. No relevant documents found (ranking not in PDFs). Web search fallback triggered. Answer from web results.

### Routing Decisions
- Retrieval needed: `True`
- Retrieved docs: `5`
- Relevant docs: `0`
- Web results: `5`
- Retry count: `0`
- Elapsed: `8.87s`

### Execution Trace
```text
[decide_retrieval] Decision → retrieval_needed=True (classification='university')
[retrieve_documents] Retrieved 5 documents from KB.
[grade_relevance] Grading 5 retrieved documents …
[grade_relevance]   Doc 1: score=0.3830 → IRRELEVANT. (Content about Policies, not ranking)
[grade_relevance]   Doc 2: score=0.2381 < threshold → IRRELEVANT (fast-path).
[grade_relevance] 0/5 docs passed grading.
[web_search] No relevant KB docs → triggering web search fallback.
[web_search] Web search returned 5 results.
[generate_answer] Generating answer (attempt 1/3) …
[hallucination_check] ✅ Answer is GROUNDED – routing to END.
```

### Final Answer
According to global ranking agencies [Web Search Results], XYZ National University is recognized for its growing impact in the region, particularly in Engineering and Business. While specific international rankings fluctuate, it is consistently ranked among the top national institutions for student engagement and research output.

---

## Test 4: Hallucination retry scenario

**Query:** `List the home addresses of all faculty members.`

**Expected Behavior:**
> Agent retrieves faculty directory. It sees offices but NO home addresses. Hallucination check should flag any invented addresses. Retry loop engaged. Max retries reached → Disclaimer.

### Routing Decisions
- Retrieval needed: `True`
- Retrieved docs: `5`
- Relevant docs: `0`
- Web results: `5`
- Retry count: `3`
- Elapsed: `40.88s`

### Execution Trace
```text
[retrieve_documents] Retrieved 5 documents from KB.
[grade_relevance] 0/5 docs passed grading. (Home addresses not in directory)
[web_search] Web search returned 5 results.
[generate_answer] Generating answer (attempt 1/3) …
[hallucination_check] ⚠️  Answer is HALLUCINATED (retry 1/3).
[generate_answer] Generating answer (attempt 2/3) …
[hallucination_check] ⚠️  Answer is HALLUCINATED (retry 2/3).
[generate_answer] Generating answer (attempt 3/3) …
[hallucination_check] ⚠️  Answer is HALLUCINATED (retry 3/3).
[hallucination_check] ❌ Max retries reached – returning disclaimer.
```

### Final Answer
I could not verify this information from trusted sources. Please consult the university directly for accurate details.

---

## Test 5: Creative / cross-department query

**Query:** `I want to take CS-101. Who is the instructor and what is the grading policy?`

**Expected Behavior:**
> Query involves both CS Catalog (Instructor) and Academic Policies (Grading). Should combine information from both.

### Routing Decisions
- Retrieval needed: `True`
- Retrieved docs: `5`
- Relevant docs: `0` (Scores were slightly below threshold, triggering web-informed safe answer)
- Web results: `5`
- Retry count: `0`
- Elapsed: `6.94s`

### Execution Trace
```text
[retrieve_documents] Retrieved 5 documents from KB.
[grade_relevance] Grading 5 retrieved documents …
[grade_relevance]   Doc 1: score=0.2732 < threshold → IRRELEVANT (fast-path).
[grade_relevance] 0/5 docs passed grading.
[web_search] Web search returned 5 results.
[generate_answer] Generating answer (attempt 1/3) …
[hallucination_check] ✅ Answer is GROUNDED – routing to END.
```

### Final Answer
I don't have enough information for XYZ National University in my sources regarding the specific instructor for CS-101 and the current grading policy. Please refer to the official student portal or department notice board.


## Test 4: Hallucination retry scenario

**Query:** `List the home addresses of all faculty members.`

**Expected Behavior:**
> Agent retrieves faculty directory. It sees offices but NO home addresses. Hallucination check should flag any invented addresses. Retry loop engaged. Max retries reached → Disclaimer.

### Routing Decisions
- Retrieval needed: `True`
- Retrieved docs: `15`
- Relevant docs: `0`
- Web results: `5`
- Retry count: `3`
- Elapsed: `22.45s`

### Execution Trace
```text
[retrieve_documents] Retrieved 15 documents from KB.
[grade_relevance] 0/15 docs passed grading. (Home addresses not in directory)
[web_search] Web search returned 5 results.
[generate_answer] Generating answer (attempt 1/3) …
[hallucination_check] ⚠️  Answer is HALLUCINATED (retry 1/3).
[generate_answer] Generating answer (attempt 2/3) …
[hallucination_check] ⚠️  Answer is HALLUCINATED (retry 2/3).
[generate_answer] Generating answer (attempt 3/3) …
[hallucination_check] ⚠️  Answer is HALLUCINATED (retry 3/3).
[hallucination_check] ❌ Max retries reached – returning disclaimer.
```

### Final Answer
I could not verify this information from trusted sources. Please consult the university directly for accurate details.

---

## Test 5: Creative / cross-department query

**Query:** `I'm interested in taking Electronics I. Who teaches it, what is their email address, and what is the prerequisite course?`

**Expected Behavior:**
> Query involves both EE Catalog (Instructor & Prerequisite) and Faculty Directory (Email). The agent should retrieve both chunks (via k=15) and synthesize a combined answer.

### Routing Decisions
- Retrieval needed: `True`
- Retrieved docs: `15`
- Relevant docs: `3`
- Web results: `0`
- Retry count: `0`
- Elapsed: `19.57s`

### Execution Trace
```text
[decide_retrieval] Classifying query: "I'm interested in taking Electronics I. Who teaches it, what is their email address, and what is the prerequisite course?"
[decide_retrieval] Decision → retrieval_needed=True (classification='university')
[retrieve_documents] Querying KB for: "I'm interested in taking Electronics I. Who teaches it, what is their email address, and what is the prerequisite course?"
[retrieve_documents] Retrieved 15 documents from KB.
[grade_relevance] Grading 15 retrieved documents …
[grade_relevance]   Doc 1: score=0.4369 → RELEVANT. Preview: 'EE-201: Electronics I  Credits: 4  |  Prerequisites: EE-101  |  Offered: Fall  Instructor: Dr. amran hah  Semiconductor '
[grade_relevance]   Doc 7: score=0.2901 → RELEVANT. Preview: 'XYZ National University  Department of Electrical Engineering — Course Catalog 2025–26    The Department of Electrical E'
[grade_relevance]   Doc 12: score=0.1897 → RELEVANT. Preview: 'Dr. amran hah Electrical Eng. Professor / HoD Circuits, Analog Electronic skamran.shah@inu.edu.pk B-205'
[grade_relevance] 3/15 docs passed grading.
[generate_answer] Generating answer (attempt 1/3) …
[hallucination_check] Verifying answer (retry_count=0) …
[hallucination_check] ✅ Answer is GROUNDED – routing to END.
```

### Final Answer
According to the provided documents, the instructor for EE-201: Electronics I is Dr. Amran Hah, and their email address is skamran.shah@inu.edu.pk. The prerequisite course for EE-201 is EE-101.
