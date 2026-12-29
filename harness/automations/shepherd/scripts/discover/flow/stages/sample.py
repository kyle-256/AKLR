"""③ The sample: a kept one, or one taken on a machine, held to admission and kept (discover.new_sample.take). One
more machine is asked for only in place of one that was made and never ran the job; a job that ran and did not end well
ends the run. Each machine that was made counts as a start against the limits."""

from discover import new_sample, provider, registry
from discover.flow import state
from discover.flow.interface import Done, Stage, Stop

MACHINE = "new sample: machine"


class Sample(Stage):
    name, label, needs = "sample", "③", ("preflight",)

    def run(self, context, out):
        facts = context.facts("preflight")
        try:
            if facts["reused"]:
                entry = next(e for e in registry.samples_of(context.samples) if e["id"] == facts["sample"])
                registry.verify(entry)
                how = "a kept sample"
            else:
                entry, how = self._take(context, out, facts)
        except StopIteration:
            raise Stop("no_such_sample", "reading the list of samples", facts["sample"]) from None
        except registry.Refused as error:
            raise Stop("sample_changed", "reading the kept sample", str(error)) from error
        state.write_json(out / "entry.json", entry)
        return Done({"entry": "entry.json"}, {"sample": entry["id"], "how": how})

    def _take(self, context, out, facts):
        for go in (1, 2):
            work = out / f"try-{go}"
            work.mkdir()
            record = work / "new/machine.json"
            with context.machine(facts["gpus"], facts["machine_seconds"], record):
                try:
                    queue_s = context.queue_s(None)
                    target, runner_file = context.target(), context.runner_file
                    asked = {"queue_s": queue_s, "grant": context.admission()}
                    return new_sample.take(target, runner_file, work, context.samples, **asked)
                except new_sample.Stop as stop:
                    if stop.stage == MACHINE and go == 1 and provider.never_ran(record):
                        context.log(f"the machine never ran the job, asking once more: {stop.why}")
                        continue
                    if stop.stage == MACHINE and provider.held_s(record) is None:  # none made, or none ran it
                        raise Stop("machine_not_made", "asking for a machine", stop.why) from stop
                    reason = stop.stage.removeprefix("new sample: ")
                    raise Stop(reason, "taking the sample", stop.why) from stop
        raise AssertionError("unreachable")
