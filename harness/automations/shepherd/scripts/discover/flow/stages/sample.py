"""③ The sample: a kept one, or one taken on a machine, held to admission and kept (discover.new_sample.take). A
machine that failed is asked for once more; a second failure ends the run, and each start counts against the limits."""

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
                    return new_sample.take(target, runner_file, work, context.samples, queue_s=queue_s)
                except new_sample.Stop as stop:
                    # a request refused, or waited out, is not asked again at once: it would only repeat
                    if stop.stage == MACHINE and provider.held_s(record) is None:
                        raise Stop("machine_not_made", "asking for a machine", stop.why) from stop
                    if stop.stage != MACHINE or go == 2:
                        step = "taking the sample" if stop.stage != MACHINE else "taking the sample, twice"
                        raise Stop(stop.stage.removeprefix("new sample: "), step, stop.why) from stop
                    context.log(f"the machine failed, asking once more: {stop.why}")
        raise AssertionError("unreachable")
