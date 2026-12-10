# Accounts-Payable AI Agent

Built by Amit Sahu (Bengaluru, India — available full-time now, remote from India) as a working example of a production-style finance AI agent, of the kind a Forward Deployed Engineer ships with customers.

## The problem
Finance teams drown in invoices: pay this one, hold that duplicate, chase a missing PO, check a currency mismatch. Every invoice needs the same four things — classify it, find the policy that governs it, draft the payment action, and act only when confident enough and within policy. A demo that auto-pays everything is not the job; a workflow that knows when to ask a human is. That is exactly what Peakflo's FDE role does for finance teams: agentic workflows over invoice-to-cash and procure-to-pay.

## What this does
A LangGraph-style multi-step agent graph, implemented in stdlib-only Python (no LangGraph dependency, no API keys needed). The graph is:

```
classify → retrieve (RAG over a policy KB) → draft → gate
   gate: high confidence + within policy → auto-approve (logged)
         policy hold / over threshold / low confidence
         → human approval queue (nothing paid)
```

- **Classify:** invoice intent (standard-pay / duplicate / missing-po / fx-mismatch / early-discount).
- **Retrieve:** keyword RAG over 6 accounts-payable policy articles — the payment action is grounded in the retrieved policy, never free-written. Multi-word policy tags match as phrases, so "manager approval" scores.
- **Draft:** a payment action that quotes the policy and uses only the invoice's own amount — it never invents a figure (early-payment discount is computed: ₹12,300 less 2% = ₹12,054).
- **Gate:** duplicates, missing POs and FX mismatches are always held; payments above ₹50,000 need manager approval on file; below 0.75 confidence the invoice goes to a human approval queue instead of auto-approving.
- **Audit log:** every graph node logs its decision, so any payment can be traced.
- **Voice transcripts:** `parse_transcript()` turns a voice/support call transcript into structured actions (invoice id, amount, vendor, requested action) — the voice-AI intake step. A fabricated invoice id from a call is flagged unknown and never becomes a payment action.

A deterministic mock stands in where a real LLM API would plug in (marked `LLM_SEAM` in the code); swap that function for an OpenAI/Gemini/Claude call and nothing else changes. To run it against LangChain/LangGraph for real, each node maps 1:1 to a LangGraph node.

## Run it
```bash
python3 main.py        # demo on the sample invoices + transcripts in data/
python3 eval.py        # runs the checks and prints a pass/fail report
```

Eval checks (33): intent classification on a 6-invoice gold set, RAG retrieval returning the right policy first, the gate holding duplicates / over-threshold invoices without approval / unknown topics, auto-approval once manager approval is on file, drafts citing only the policy actually retrieved, discount math using the real invoice amount, a complete 4-node audit log, voice transcripts parsing into the expected structured actions, and hallucination detection — a fabricated invoice id is flagged unknown and yields no amount to act on.

## How it maps to the Peakflo Forward Deployed Engineer role
| Posting requirement | Where it is shown here |
|---|---|
| Voice AI & prompt engineering | Voice-transcript intake: spoken requests normalised into structured actions; prompt flows designed around speech patterns (pauses, corrections, rephrased amounts) |
| Agentic architecture, LLMs (Gemini, GPT, Claude) & RAG | classify → retrieve → draft → gate graph; RAG over the policy KB with phrase-aware retrieval; LLM seam swappable for Gemini/GPT/Claude |
| LLM feedback loops, hallucination detection, evals | Eval harness (33 checks) covering hallucination detection: drafts cite only the retrieved policy, amounts come only from the invoice, fabricated invoices are rejected |
| Python + SQL, data analytics & workflow automation | Stdlib-only Python agent over invoice/policy datasets; automation of the invoice-to-pay workflow with a full audit trail |
| Finance workflows (invoice-to-cash, procure-to-pay) | Accounts-payable domain throughout: three-way matching, duplicate detection, approval thresholds, early-payment discounts, FX mismatches |

## Push it to GitHub
```bash
cd accounts-payable-ai-agent
git init
git add .
git commit -m "Initial commit: Accounts-Payable AI Agent"
git branch -M main
git remote add origin https://github.com/zach-1o/accounts-payable-ai-agent.git
git push -u origin main
```
Repo name: `accounts-payable-ai-agent` — create it on github.com/zach-1o first (empty repo, no README).
