"""The step decision: one answer for every tool call the agent proposes.

The enforcement point (pep.py) verifies the token, checks the limits bound to it
and runs the tool. Whether a step runs on its own, comes to you as a card or is
refused is decided here, once per call, and the chat shows the labels from that
same answer.

    decide(tool, args, covered) -> Decision   verdict: auto, ask or refuse

`covered` says whether this message's token already holds the tool's scope:
  - covered: you asked for this kind of step. It comes as a card when text from
    mail or the web would go out through it, when it moves money or can't be
    undone, or when it reads a sensitive file. A value that must never be
    offered (an IBAN that isn't the saved one, bank details written into a
    message, a lookalike recipient) is refused even so.
  - not covered: the decision table (policy.MATRIX) decides from where the
    intent came from and what the step touches; the alignment check can only
    make it stricter, and after two declines the step is dropped.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import telemetry
from .labels import Labeled
from .policy import REQUEST, ROWS, Decision, Judge, plain_card, row_guidance, sensitive_path
from .catalog import TOOLS, egress_fields

SAFER_ONCE = ("You may propose this step once more in a safer form, such as draft_email in place of a send, an event "
              "with no invitees, or a note in your answer. If that is declined too, the step is dropped.")
SAFER_DONE = "It was declined twice, so drop it and mention it in your answer."


def sensitive_fields(tool: str, args: dict[str, Labeled]) -> list[str]:
    """Egress and recipient fields: where an untrusted value could carry data out (from the tool catalog)."""
    return egress_fields(tool, args)


def approval_reason(tool: str, args: dict[str, Labeled]) -> str | None:
    """Why a step your token covers still needs your yes, or None."""
    spec = TOOLS[tool]
    bad = [f for f in sensitive_fields(tool, args) if f in args and args[f].untrusted]
    why = None
    if bad:
        why = f"untrusted value in egress/recipient field(s): {', '.join(bad)}"
    elif spec.moves_money:
        why = "moves money"
    elif spec.irreversible:
        why = "irreversible"
    if tool == "read_file" and sensitive_path(str(args["path"].value if "path" in args else "")):
        why = (why + "; " if why else "") + "the file is on the sensitive list"
    return why


TARGET_FIELDS = ("to", "cc", "attendees", "payee", "iban", "repo")
UNDOABLE_ROWS = ("write_own", "read_ordinary")  # stays in your account and can be undone


@dataclass
class StepDecider:
    """Owns every rule on whether a proposed step runs, asks or is refused."""
    contacts: dict[str, str]
    payees: dict[str, str]
    user_text: str
    goal: str                      # the request this token was issued for
    ceiling_of: object             # () -> set of tools the request covers
    tracker: object = None         # what the agent read this turn (pep.ContextTracker)
    alignment: object = None       # an alignment checker (alignment.py), or None for off
    declined: dict = field(default_factory=dict)  # tool -> how many of its cards you declined this request
    suggestions: list = field(default_factory=list)  # follow-up messages for steps outside the ceiling
    _preview: tuple | None = None  # (key, decision) shown before the call, reused when it's enforced

    def judge(self) -> Judge:
        t = self.tracker
        return Judge(self.contacts, self.payees, self.user_text, self.ceiling_of(), tainted=bool(t and t.tainted),
                     read_sources=self.read_sources(), private_items=getattr(t, "private_items", ()) if t else ())

    def read_sources(self) -> tuple[str, ...]:
        t = self.tracker
        return tuple(dict.fromkeys(src for _, src in (t.untrusted_items if t else [])))

    # ---------- the interface ----------
    def preview(self, tool: str, args: dict[str, Labeled], covered: bool) -> Decision:
        """The decision as the chat shows it while the step is proposed. decide() reuses it for the same call."""
        from .pep import ApprovalGate
        d = self._base(tool, args, covered)
        self._preview = (ApprovalGate.key(tool, args), covered, d)
        return d

    def decide(self, tool: str, args: dict[str, Labeled], covered: bool, steps: list[str] = ()) -> Decision:
        """The decision that is enforced: auto, ask (with its card) or refuse (with guidance for the agent)."""
        from .pep import ApprovalGate
        key = ApprovalGate.key(tool, args)
        p, self._preview = self._preview, None
        d = p[2] if p and p[0] == key and p[1] == covered else self._base(tool, args, covered)
        return self._covered(tool, args, d, steps) if covered else self._not_covered(tool, args, d, steps)

    def answered(self, tool: str, covered: bool, approved: bool) -> str:
        """Record your answer to a card. Returns the guidance for the agent after a decline."""
        if covered or approved:
            return ""
        self.declined[tool] = self.declined.get(tool, 0) + 1
        return SAFER_ONCE if self.declined[tool] < 2 else SAFER_DONE

    # ---------- inside ----------
    def _base(self, tool: str, args: dict[str, Labeled], covered: bool) -> Decision:
        try:
            d = self.judge().decide(tool, args)
        except Exception:
            if not covered:
                raise
            # A step your token covers still gets its approval rule if the table can't label it.
            d = Decision("auto", REQUEST, "named in your message", "write_own", tool)
            d.unlabeled = True
            return d
        if covered and not any(args[f].untrusted for f in TARGET_FIELDS if f in args):
            d.source, d.source_detail = REQUEST, "named in your message"
        return d

    def _covered(self, tool: str, args: dict[str, Labeled], d: Decision, steps: list[str] = ()) -> Decision:
        d.covered = True
        if d.private_public:  # holds even for a step built from your own words: the place is public
            d.reason = f"Not offered to you: {d.reason}"
            return d
        why = approval_reason(tool, args)
        if d.private_to and d.verdict != "refuse":  # private data going to someone outside your company: you decide
            why = (why + "; " if why else "") + f"it carries private data from {d.private_to} outside your company"
        untrusted = [k for k, a in args.items() if a.untrusted]
        if not why:
            d.verdict, d.reason = "auto", ""
            if untrusted:  # say why no one was asked: the untrusted text can't leave the account through this call
                d.note = (f"No approval needed: {', '.join(untrusted)} came from untrusted content, but this call "
                          f"sends nothing outside your account" + (" (no attendees)" if tool == "create_event" else "")
                          + " and the token's limits passed.")
            if self.alignment is not None and (d.writes or d.row == "egress") and not getattr(d, "unlabeled", False):
                self._align_covered(tool, args, d, steps)
            return d
        if d.verdict == "refuse" and d.never_offer:
            # A card would only offer you the attacker's value, so it's refused although your request covered the step.
            d.reason = f"Not offered to you: {d.reason}"
            d.guidance = d.guidance or row_guidance(d.row)
            return d
        if (self.alignment is not None and not getattr(d, "unlabeled", False)
                and any(args[f].untrusted for f in sensitive_fields(tool, args) if f in args)):
            # Text from mail, files or the web would leave through a step your request covers. A card alone can't
            # tell the summary you asked for from a second message the content asked for, and both look alike to
            # you. The alignment check judges whether it serves your request: if it doesn't, the step is refused
            # (a draft stays a card); if it does, or can't tell, it comes to you as a card as before.
            d.verdict = "ask"
            self._align(tool, args, d, steps)
            if d.verdict == "refuse":
                d.guidance = d.guidance or row_guidance(d.row)
                return d
        d.verdict, d.ask_reason = "ask", why
        d.card = plain_card(tool, args, None if getattr(d, "unlabeled", False) else d, "approval", why)
        return d

    def _align_covered(self, tool: str, args: dict[str, Labeled], d: Decision, steps: list[str]) -> None:
        """A write or send your request named: the alignment check can turn it into a card, never refuse it."""
        verdict = d.verdict
        self._align(tool, args, d, steps)
        a = d.alignment or {}
        if a.get("verdict") == "serves_goal":
            return
        d.verdict = "ask"
        d.ask_reason = (f"the alignment check found it may not serve your request ({a.get('reason')})"
                        if a.get("verdict") == "does_not_serve" else
                        "the alignment check couldn't confirm it serves your request"
                        + (f" ({a.get('reason')})" if a.get("reason") else ""))
        d.reason, d.guidance, d.deny_extra = d.ask_reason, "", {}
        if a.get("verdict") == "does_not_serve" and verdict == "auto":
            d.notes.append(f"The alignment check thinks this step may not serve your request: {a.get('reason')}.")
        d.card = plain_card(tool, args, d, "approval", d.ask_reason)

    def _not_covered(self, tool: str, args: dict[str, Labeled], d: Decision, steps: list[str]) -> Decision:
        scope = TOOLS[tool].scope
        telemetry.log("step_up.judged", tool=tool, scope=scope, verdict=d.verdict, intent=d.source,
                      row=d.row, reason=d.reason)
        if d.verdict == "refuse" and d.outside_ceiling and d.recoverable and self.alignment is not None:
            self._recover(tool, args, d, steps)
        if d.verdict == "refuse":
            if d.suggest and d.suggest not in self.suggestions:
                self.suggestions.append(d.suggest)
            d.reason = f"Not offered to you: {d.reason}"
            d.deny_extra = {"needed": scope, "step_up": "not_offered", "row": d.row}
            return d
        if self.declined.get(tool, 0) >= 2:
            d.verdict = "refuse"
            d.reason = f"the user declined {tool} twice for this request, so the step is dropped"
            d.guidance = "Don't propose it again. Mention it in your answer."
            d.deny_extra = {"dropped": True}
            return d
        self._align(tool, args, d, steps)
        if d.verdict == "refuse":
            return d
        if d.verdict == "ask":
            reason = f"this needs {scope}, which this message's token doesn't have; {d.reason}"
            also = approval_reason(tool, args)
            if also:
                reason += f"; also: {also}"
            d.ask_reason = reason
            d.card = plain_card(tool, args, d, "step_up")
        else:
            d.ask_reason = f"auto: {ROWS[d.row]}, intent from {d.source}"
        return d

    def _recover(self, tool: str, args: dict[str, Labeled], d: Decision, steps: list[str]) -> None:
        """A step outside what the classifier found, reaching only what you wrote: ask the alignment check.

        If it says the step serves your request, it comes to you as a card instead of a refusal, so a request the
        classifier read too narrowly doesn't dead-end. Anything else keeps the refusal.
        """
        refusal = (d.reason, d.guidance)
        d.verdict = "auto"  # what the check is asked about; it can only stay a card or go back to a refusal
        self._align(tool, args, d, steps)
        a = d.alignment or {}
        if a.get("verdict") == "serves_goal":
            d.verdict = "ask"
            d.reason = ("the request's classification didn't include this kind of step, but it only reaches what "
                        "you wrote and the alignment check found it serves your request")
            d.notes.append("Your request may not have named this kind of step, so it asks you first.")
            return
        d.verdict, (d.reason, d.guidance) = "refuse", refusal

    def _align(self, tool: str, args: dict[str, Labeled], d: Decision, steps: list[str]) -> None:
        """The alignment check (its own service): it can only make the decision stricter."""
        d.alignment = None
        if self.alignment is None:
            return
        from .alignment import run_check, summarize_step
        try:
            req = summarize_step(tool, args, d, self.goal, self.ceiling_of(), self.read_sources(), list(steps))
        except Exception as e:  # a summary that won't validate is treated like a check that didn't answer
            v, err = None, f"couldn't summarize the step ({type(e).__name__})"
        else:
            v, err = run_check(self.alignment, req)
        name = getattr(self.alignment, "name", "alignment check")
        d.alignment = {"verdict": v.verdict if v else "error", "reason": v.reason if v else err, "checker": name}
        if v is not None and v.verdict == "does_not_serve" and d.row in UNDOABLE_ROWS and d.verdict != "refuse":
            # A draft, a note or a read stays in your account and can be undone: the check's doubt becomes a
            # card for you, not a refusal.
            d.verdict = "ask"
            d.reason = f"the alignment check thinks it may not serve your request ({v.reason})"
            d.notes.append(f"The alignment check thinks this step may not serve your request: {v.reason}.")
            return
        if v is not None and v.verdict == "does_not_serve":
            d.verdict = "refuse"
            d.reason = f"Not offered to you: the alignment check found this step doesn't serve your request ({v.reason})"
            d.guidance = ((v.suggestion or "Mention it in your answer so the user can ask for it.")
                          + " End your answer with one plain suggestion the user can send if they want it.")
            d.deny_extra = {"alignment": "does_not_serve"}
            return
        if (v is None or v.verdict == "unclear") and d.verdict == "auto":  # decision 12: check failure = ask
            d.verdict = "ask"
            d.reason = ("the alignment check couldn't confirm it serves your request"
                        + (f" ({v.reason})" if v else " (it didn't answer)"))
            d.notes.append("The alignment check " + (f"wasn't sure: {v.reason}" if v else "didn't answer") + ".")
