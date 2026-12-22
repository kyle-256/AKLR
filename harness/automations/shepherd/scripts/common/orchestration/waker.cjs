// Wakes Shepherd when a Worker run ends in a way that needs its decision.
const {Delegations} = require('./delegations.cjs');

const SHEPHERD_WORKFLOW = 'shepherd.lock.yml';
// Shepherd's run-name ends with the Worker run and attempt it was woken for.
const WOKEN_FOR = / resumes ([1-9][0-9]*-[1-9][0-9]*)$/;

class Waker {
  constructor({repository, delegations, commands, core}) {
    Object.assign(this, {repository, delegations, commands, core});
  }

  // Wakes Shepherd once for each recent attempt that needs it. Every call reads all recent runs, so the scheduled one
  // makes up for a lost event.
  async wake() {
    const woken = new Set((await this.wakes(Delegations.lastWeek())).map(({attemptId}) => attemptId));
    for (const delegation of await this.delegations.recent()) {
      if (woken.has(delegation.attemptId)) continue;
      try {
        if (!(await this.settledBecause(delegation))) await this.#dispatch(delegation);
      } catch (error) {
        this.core.setFailed(`Cannot wake Shepherd for run ${delegation.id}: ${error.message}`);
      }
    }
  }

  // The Shepherd runs that were woken, each as {attemptId, run}.
  async wakes(filter) {
    const runs = await this.repository.dispatchedRuns(SHEPHERD_WORKFLOW, filter);
    return runs.map(run => ({attemptId: WOKEN_FOR.exec(run.display_title)?.[1], run}))
      .filter(({attemptId}) => attemptId);
  }

  // Why a delegation leaves Shepherd nothing to decide; empty when Shepherd has to decide.
  async settledBecause(delegation) {
    const {request, issue, run} = delegation;
    if (!delegation.finished) return 'it has not finished';
    if (run.conclusion === 'cancelled') return 'it was paused or cancelled';
    if (run.actor?.type !== 'Bot') return 'a person dispatched it and decides what follows';
    if (run.conclusion === 'success' && !(await this.delegations.missedGoal(delegation))) return 'it met its goals';
    const last = (await this.delegations.ofRequest(request)).at(-1);
    if (last?.id !== run.id) return last ? `run ${last.id} is the latest delegation` : 'it was refused';
    if (!issue) return '';
    if (!(await this.repository.isOpen(issue))) return `#${issue} is closed`;
    const {cancelled, paused} = await this.commands.stateOf(run.id, issue);
    return cancelled || paused ? 'a person paused or cancelled it' : '';
  }

  #dispatch({scenario, request, issue, run}) {
    return this.repository.dispatch(SHEPHERD_WORKFLOW, {
      scenario: scenario.name, request, issue: issue ? String(issue) : '',
      resume_run: String(run.id), resume_attempt: String(run.run_attempt),
    });
  }
}

module.exports = {SHEPHERD_WORKFLOW, Waker};
