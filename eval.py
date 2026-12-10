"""Eval harness for the accounts-payable agent.

Checks the graph end to end on gold cases: intent classification,
RAG retrieval over the policy KB, the confidence + policy gate, the
audit trail, voice-transcript parsing, and hallucination detection
(drafts must stay grounded in the retrieved policy and the real
invoice — no invented amounts, policies, or invoices). Prints
PASS/FAIL per check and exits non-zero if anything fails.
"""
import sys

from main import (classify, draft, gate, load, parse_transcript, retrieve,
                  run_agent)

CHECKS = []


def check(name, ok, detail=""):
    CHECKS.append((name, ok, detail))
    print("%s %s %s" % ("PASS" if ok else "FAIL", name,
                        ("— " + detail) if detail else ""))


def main():
    policies = load("policies.json")
    invoices = {i["id"]: i for i in load("invoices.json")}
    transcripts = load("transcripts.json")

    # 1. Intent classification on the gold set.
    gold_intent = {"INV-1001": "standard-pay", "INV-1002": "duplicate",
                   "INV-1003": "standard-pay", "INV-1004": "early-discount",
                   "INV-1005": "missing-po", "INV-1006": "fx-mismatch"}
    for iid, want in gold_intent.items():
        got = classify(invoices[iid])
        check("intent %s == %s" % (iid, want), got == want, "got %s" % got)

    # 2. RAG retrieval returns the right policy first.
    gold_policy = {"INV-1001": "POL-01", "INV-1002": "POL-02",
                   "INV-1003": "POL-03", "INV-1004": "POL-04",
                   "INV-1005": "POL-05", "INV-1006": "POL-06"}
    for iid, want in gold_policy.items():
        top = retrieve(invoices[iid], policies)[0]
        check("retrieve %s -> %s" % (iid, want),
              top[0]["id"] == want, "got %s (score %d)" % (top[0]["id"], top[1]))

    # 3. Confidence + policy gate.
    # A duplicate is held even though retrieval is confident.
    r = run_agent(invoices["INV-1002"], policies)
    check("duplicate held for approval",
          r["outcome"]["status"] == "queued-for-approval",
          "got %s" % r["outcome"]["status"])
    check("duplicate never auto-approved",
          r["outcome"]["approved_by"] is None)
    # A clean low-value invoice auto-approves.
    r = run_agent(invoices["INV-1001"], policies)
    check("clear invoice auto-approves",
          r["outcome"]["status"] == "auto-approved")
    # Above the Rs 50,000 threshold with no manager approval: queued.
    r = run_agent(invoices["INV-1003"], policies)
    check("over-threshold invoice queued without approval",
          r["outcome"]["status"] == "queued-for-approval"
          and "threshold" in r["outcome"]["reason"],
          "got %s" % r["outcome"]["reason"])
    # Same invoice WITH manager approval: auto-approves.
    approved = dict(invoices["INV-1003"], approved=True)
    r = run_agent(approved, policies)
    check("over-threshold invoice auto-approves once approved",
          r["outcome"]["status"] == "auto-approved",
          "got %s" % r["outcome"]["status"])
    # An invoice with no matching policy topic is queued, never paid.
    mystery = {"id": "INV-9998", "vendor": "Facilities Co",
               "amount": 5000, "currency": "INR", "po": None,
               "text": "The office coffee machine is leaking on the third floor."}
    r = run_agent(mystery, policies)
    check("unknown topic queued for approval",
          r["outcome"]["status"] == "queued-for-approval")

    # 4. Drafts are grounded in the retrieved policy (hallucination check).
    r = run_agent(invoices["INV-1001"], policies)
    check("draft cites the retrieved policy",
          "Three-way matching before payment" in r["outcome"]["action"])
    # The draft quotes the policy it actually retrieved — never another one.
    for iid in invoices:
        r = run_agent(invoices[iid], policies)
        top_title = retrieve(invoices[iid], policies)[0][0]["title"]
        check("draft %s cites only its retrieved policy" % iid,
              top_title in r["outcome"]["action"],
              "expected '%s'" % top_title)

    # 5. Amounts in the draft come only from the invoice — nothing invented.
    r = run_agent(invoices["INV-1004"], policies)
    check("discount draft uses the real invoice amount",
          "12,300" in r["outcome"]["action"]
          and "12,054" in r["outcome"]["action"]
          and "246" in r["outcome"]["action"],
          r["outcome"]["action"][:120])

    # 6. Every run produces a full audit log (one entry per graph node).
    r = run_agent(invoices["INV-1005"], policies)
    check("audit log covers all 4 nodes", len(r["audit_log"]) == 4,
          "%d entries" % len(r["audit_log"]))
    check("audit log records the gate decision",
          any(l.startswith("gate:") for l in r["audit_log"]))

    # 7. Voice transcripts parse into the expected structured actions.
    invoice_list = list(invoices.values())
    for tr in transcripts[:3]:
        p = parse_transcript(tr, invoice_list)
        want = tr["expected"]
        ok = (p["invoice_id"] == want["invoice_id"]
              and p["amount"] == want["amount"]
              and p["currency"] == want["currency"]
              and p["vendor"] == want["vendor"]
              and p["action"] == want["action"]
              and p["known_invoice"] is True)
        check("transcript %s parses correctly" % tr["id"], ok, str(p))

    # 8. Hallucination detection: a fabricated invoice id from a call is
    #    flagged unknown and never becomes a payment action.
    p = parse_transcript(transcripts[3], invoice_list)
    check("fabricated invoice flagged unknown",
          p["invoice_id"] == "INV-9999" and p["known_invoice"] is False,
          str(p))
    check("fabricated invoice yields no amount to act on",
          p["amount"] is None and p["vendor"] is None)

    failed = [c for c in CHECKS if not c[1]]
    print("\n%d/%d checks passed." % (len(CHECKS) - len(failed), len(CHECKS)))
    if failed:
        print("FAILED: %s" % ", ".join(c[0] for c in failed))
        sys.exit(1)
    print("ALL PASS")


if __name__ == "__main__":
    main()
