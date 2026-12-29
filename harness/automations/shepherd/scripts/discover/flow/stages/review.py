"""⑦+ Who goes to the card. The check without a card has to have taken the change, or have decided nothing for a cause
that is the environment's; the rules of flow/reviewer.py must refuse nothing of it; and an independent agent, shown the
parsed difference alone, must clearly allow it to run on the isolated machine. What the card finds decides the rest.

Outputs of a candidate that passed: "record" ({"patch_sha256", "reviewer", "conclusion", "cause", "why"}, the keys
card/plan.py asks of a review record). A candidate of schema files alone passes without one.
"""

from discover import agents, provider
from discover.flow import rehearse, reviewer, routing, state
from discover.flow.interface import FAILED, JUDGED, PASSED, ItemStage, Outcome, Stop

STEP = "the review"


def refused(reason, why):
    return Outcome(JUDGED, reason, STEP, why, "waits_for_person")


class Review(ItemStage):
    name, label = "review", "⑦+"

    def run(self, context, out, items):
        outcomes, asked, known = {}, {}, {}
        for item in items:
            if "patch" not in context.items("patch")[item]["outputs"]:
                # schema files alone: data, which the card planner holds to what measure.py wrote and ⑦ to being
                # numbers alone. No record: there is no code to allow, and no check of code to excuse
                outcomes[item] = Outcome(PASSED, facts={"code": False})
                continue
            if why := reviewer.not_for_the_card(context.facts("verify", item)):
                outcomes[item] = Outcome(JUDGED, "not_for_the_card", STEP, why, "cannot_judge")
                continue
            patch = context.output("patch", "patch", item)
            try:
                changes = reviewer.before_and_after(context.runner["tree"], context.fixed["tree"], patch)
            except (ValueError, OSError) as error:
                outcomes[item] = refused("unreadable_patch", str(error))
                continue
            if faults := reviewer.screen(changes):
                outcomes[item] = refused("screened", "; ".join(faults)[:1000])
                continue
            asked[item] = (reviewer.digest_of(patch), reviewer.shown(changes))
            if where := context.facts("verify", item).get("value_read"):
                known[item] = routing.reads_a_value(where)
        for item, (digest, text) in asked.items():
            provider.put(out / f"{item}.diff", text)
        if not asked:
            return outcomes
        try:
            if context.rehearsal:
                answers, name = rehearse.review_answers(context, asked), "stand-in"
            else:
                answers = reviewer.ask(asked, out, context.model_budget(out), known=known)
                name = f"agent:{agents.MODEL}"
        except reviewer.Spent as error:
            raise Stop("limit_model_use", STEP, str(error)) from error
        except (RuntimeError, OSError, ValueError) as error:  # no answer was asked for: a resumed run asks
            return outcomes | {item: Outcome(FAILED, "not_asked", STEP, str(error)) for item in asked}
        for item, (digest, _) in asked.items():
            allowed, why = reviewer.read_answer(answers.get(item), digest)
            if not allowed:
                outcomes[item] = refused("not_allowed", why)
                continue
            record = {"patch_sha256": digest, "reviewer": name, "conclusion": reviewer.ALLOWED, "why": why}
            # the cause is the check's, never the reviewer's
            record["cause"] = reviewer.cause_of(context.facts("verify", item))
            # for the person who reads the record: the agent judges where code may run and is not shown this
            if differs := context.facts("triage", item).get("numeric_difference"):
                record["left_for_a_person"] = routing.left_open(differs)
            if item in known:
                record["reads_a_value"] = known[item]
            state.write_json(out / f"{item}.json", record)
            outcomes[item] = Outcome(PASSED, outputs={"record": f"{item}.json"})
        return outcomes
