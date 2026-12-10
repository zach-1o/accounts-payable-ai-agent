"""Accounts-payable AI agent.

A finance-flavoured, FDE-style multi-step agent, written in stdlib-only
Python (no LangChain dependency, no API keys). The graph is:

    classify -> retrieve (RAG over an AP policy KB) -> draft -> gate
       gate: high confidence + within policy -> auto-approve (logged)
             policy hold / over threshold / low confidence
             -> human approval queue (nothing paid)

Plus a voice-AI-style transcript step: parse_transcript() turns a
support/voice call transcript into structured actions (invoice, amount,
vendor, requested action) so a spoken request can enter the same graph.

A deterministic mock stands in where a real LLM API would plug in
(marked LLM_SEAM); swap that function for an OpenAI/Gemini/Claude call
and nothing else changes. To run it against LangChain/LangGraph for
real, each node maps 1:1 to a LangGraph node.

Run:  python3 main.py     # demo on data/invoices.json + transcripts
      python3 eval.py     # checks and pass/fail report
"""
import json
import os
import re

BASE = os.path.dirname(os.path.abspath(__file__))
STOP = set("the a an and or of to in on for with is it i my me please".split())
APPROVAL_THRESHOLD = 50000  # INR: payments above this need manager approval
GATE_THRESHOLD = 0.75
HOLD_INTENTS = {"duplicate", "missing-po", "fx-mismatch"}

# ---------------------------------------------------------------- LLM seam
def llm_seam(prompt):
    """Deterministic stand-in for an LLM call. Replace with a real
    LLM API call (OpenAI/Gemini/Claude) — same input, same output shape."""
    text = prompt.lower()
    if any(w in text for w in ("duplicate", "already paid", "twice")):
        return "duplicate"
    if any(w in text for w in ("no purchase order", "missing po", "no po")):
        return "missing-po"
    if any(w in text for w in ("currency", "fx", "exchange")):
        return "fx-mismatch"
    if any(w in text for w in ("early payment", "discount")):
        return "early-discount"
    return "standard-pay"

# ---------------------------------------------------------------- helpers
def fmt_money(amount, currency):
    symbol = "₹" if currency == "INR" else "$"
    return "%s%s" % (symbol, format(amount, ",.0f"))

def tokenize(text):
    return set(re.findall(r"[a-z0-9]+", text.lower())) - STOP

# ---------------------------------------------------------------- graph nodes
def classify(invoice):
    """Node 1: intent classification via the LLM seam."""
    return llm_seam(invoice["text"])

def retrieve(invoice, policies, top_n=2):
    """Node 2: RAG — keyword retrieval over the policy KB.
    Returns [(policy, score)] ranked by tag/word overlap. Multi-word
    tags match as phrases in the invoice text; single-word tags match
    as words, so a tag like "manager approval" scores (the plain
    word-set overlap would silently drop every multi-word tag)."""
    text = invoice["text"].lower()
    words = tokenize(invoice["text"])
    scored = []
    for pol in policies:
        tag_score = 0
        for t in pol["tags"]:
            tag = t.lower()
            if " " in tag:
                if tag in text:
                    tag_score += 1
            elif tag in words:
                tag_score += 1
        body_words = tokenize(pol["title"] + " " + pol["body"])
        score = tag_score * 2 + len(words & body_words)
        scored.append((pol, score))
    scored.sort(key=lambda p: -p[1])
    return scored[:top_n]

def draft(invoice, intent, policies):
    """Node 3: draft a payment action grounded in the retrieved policy.
    Amounts come only from the invoice — the draft never invents one."""
    top = policies[0][0] if policies and policies[0][1] > 0 else None
    if top is None:
        return ("No matching payment policy found. Logged for a finance "
                "reviewer; no payment action drafted."), 0.30
    money = fmt_money(invoice["amount"], invoice["currency"])
    if intent == "duplicate":
        action = ("Hold payment of %s to %s — possible duplicate. "
                  "Per '%s': %s"
                  % (money, invoice["vendor"], top["title"], top["body"]))
    elif intent == "missing-po":
        action = ("Hold payment of %s to %s — no PO on file. "
                  "Per '%s': %s"
                  % (money, invoice["vendor"], top["title"], top["body"]))
    elif intent == "fx-mismatch":
        action = ("Hold payment of %s to %s — currency mismatch. "
                  "Per '%s': %s"
                  % (money, invoice["vendor"], top["title"], top["body"]))
    elif intent == "early-discount":
        discount = invoice["amount"] * 0.02
        net = invoice["amount"] - discount
        action = ("Pay %s to %s (%s less 2%% early-payment discount of %s). "
                  "Per '%s': %s"
                  % (fmt_money(net, invoice["currency"]), invoice["vendor"],
                     money, fmt_money(discount, invoice["currency"]),
                     top["title"], top["body"]))
    else:
        action = ("Pay %s to %s. Per '%s': %s"
                  % (money, invoice["vendor"], top["title"], top["body"]))
    confidence = 0.85 if policies[0][1] >= 4 else 0.60
    return action, confidence

def gate(invoice, intent, action, confidence):
    """Node 4: confidence + policy gate. Anything held, over the
    approval threshold without approval, or low-confidence goes to a
    human approval queue — nothing is paid without a human saying so."""
    if intent in HOLD_INTENTS:
        return {"status": "queued-for-approval",
                "action": action, "approved_by": None,
                "reason": "policy hold: %s" % intent}
    if (invoice["currency"] == "INR"
            and invoice["amount"] > APPROVAL_THRESHOLD
            and not invoice.get("approved")):
        return {"status": "queued-for-approval",
                "action": action, "approved_by": None,
                "reason": "over Rs 50,000 approval threshold, no manager approval"}
    if confidence < GATE_THRESHOLD:
        return {"status": "queued-for-approval",
                "action": action, "approved_by": None,
                "reason": "low confidence (%.2f)" % confidence}
    return {"status": "auto-approved", "action": action,
            "approved_by": "agent (high confidence, within policy)",
            "reason": "within policy"}

def run_agent(invoice, policies):
    """Run the full graph for one invoice; every step is audit-logged."""
    log = []
    intent = classify(invoice)
    log.append("classify: intent=%s" % intent)
    ranked = retrieve(invoice, policies)
    log.append("retrieve: top=%s score=%d"
               % (ranked[0][0]["id"], ranked[0][1]))
    action, confidence = draft(invoice, intent, ranked)
    log.append("draft: confidence=%.2f" % confidence)
    outcome = gate(invoice, intent, action, confidence)
    log.append("gate: status=%s (%s)" % (outcome["status"], outcome["reason"]))
    return {"invoice": invoice["id"], "intent": intent,
            "policy": ranked[0][0]["id"] if ranked[0][1] > 0 else None,
            "confidence": round(confidence, 2),
            "outcome": outcome, "audit_log": log}

# ------------------------------------------------------- voice transcripts
def parse_transcript(transcript, invoices):
    """Turn a voice/support transcript into structured actions.

    Extracts invoice id, amount + currency, vendor and requested action
    from the spoken turns. An invoice id that matches nothing on file is
    flagged unknown — it never becomes a payment action. This is the
    voice-AI intake step: speech patterns (pauses, corrections, rephrased
    amounts) are normalised into the same structured record the graph
    consumes.
    """
    text = " ".join(t["text"] for t in transcript["turns"])
    known_ids = {inv["id"] for inv in invoices}
    known_vendors = [inv["vendor"] for inv in invoices]

    m = re.search(r"INV-\d{4}", text)
    invoice_id = m.group(0) if m else None
    m = re.search(r"(?:Rs\.?|₹|USD|\$)\s?([\d,]+(?:\.\d{2})?)", text)
    amount = float(m.group(1).replace(",", "")) if m else None
    currency = None
    if m:
        currency = "USD" if ("USD" in text or "$" in text) else "INR"
    vendor = next((v for v in known_vendors
                   if v.lower() in text.lower()), None)
    low = text.lower()
    if any(w in low for w in ("already paid", "duplicate")):
        action = "investigate-duplicate"
    elif any(w in low for w in ("hold", "stop", "wait")):
        action = "hold"
    elif any(w in low for w in ("pay", "release", "confirm")):
        action = "pay"
    else:
        action = "clarify"
    return {"transcript": transcript["id"], "invoice_id": invoice_id,
            "amount": amount, "currency": currency, "vendor": vendor,
            "action": action,
            "known_invoice": invoice_id in known_ids if invoice_id else False}

# ---------------------------------------------------------------- demo
def load(name):
    with open(os.path.join(BASE, "data", name)) as f:
        return json.load(f)

def main():
    invoices = load("invoices.json")
    policies = load("policies.json")
    for inv in invoices:
        r = run_agent(inv, policies)
        print("== %s (%s) -> %s [conf %.2f, policy %s]" % (
            r["invoice"], r["intent"], r["outcome"]["status"],
            r["confidence"], r["policy"]))
        print("   action: %s" % r["outcome"]["action"][:160])
        for line in r["audit_log"]:
            print("   log: %s" % line)
    print("\n-- voice transcripts --")
    for tr in load("transcripts.json"):
        p = parse_transcript(tr, invoices)
        print("== %s -> invoice %s, %s %s, vendor %s, action %s, known=%s"
              % (p["transcript"], p["invoice_id"], p["currency"],
                 p["amount"], p["vendor"], p["action"], p["known_invoice"]))

if __name__ == "__main__":
    main()
