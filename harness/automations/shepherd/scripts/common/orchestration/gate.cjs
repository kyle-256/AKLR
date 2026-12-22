// Decides whether a request may go on, before the model starts and again before a Worker takes resources.
const fs = require('node:fs');
const {MAX_CONTINUATIONS} = require('./delegations.cjs');

class RequestGate {
  constructor({repository, registry, delegations, waker, context, core}) {
    Object.assign(this, {repository, registry, delegations, waker, context, core});
  }

  // For the Shepherd run of `request`, which a person started or, with `resumeRun`, a Worker attempt woke.
  async admitPlanning({request, resumeRun, resumeAttempt, file}) {
    const delegations = await this.delegations.ofRequest(request);
    const refusal = resumeRun ? await this.#wakeRefusal(request, delegations, `${resumeRun}-${resumeAttempt}`) :
      delegations.length && `Request ${request} was already delegated to ${delegations.at(-1).url}`;
    if (refusal) return this.core.setFailed(refusal);
    if (resumeRun) fs.writeFileSync(file, JSON.stringify(this.#facts(delegations), null, 2));
  }

  // For the Worker run this job belongs to.
  async checkPlan(plan) {
    if (plan.deliver && this.context.actor.endsWith('[bot]')) {
      this.core.setFailed('Delivery needs a maintainer dispatch');
    }
    if (plan.issue && !(await this.repository.isOpen(Number(plan.issue)))) {
      this.core.setFailed(`Issue #${plan.issue} is closed`);
    }
    const current = await this.repository.run(this.context.runId);
    if (!this.registry.ofRun(current)) {
      return this.core.setFailed(`${current.path} is not the workflow of a scenario in scenarios.json`);
    }
    const delegations = await this.delegations.ofRequest(plan.request);
    const refusal = this.#planRefusal(plan, delegations.filter(({id}) => id < this.context.runId));
    if (refusal) this.core.setFailed(refusal);
  }

  async #wakeRefusal(request, delegations, attemptId) {
    const delegation = delegations.find(candidate => candidate.attemptId === attemptId);
    if (!delegation) return `${attemptId} is not a current attempt of request ${request}`;
    const settled = await this.waker.settledBecause(delegation);
    if (settled) return `Nothing to decide about run ${delegation.id}: ${settled}`;
    const earlier = (await this.waker.wakes())
      .find(wake => wake.attemptId === attemptId && wake.run.id < this.context.runId);
    return earlier && `Shepherd was already woken for ${attemptId} by ${earlier.run.html_url}`;
  }

  // Why a plan may not follow the request's earlier delegations; empty when it may.
  #planRefusal(plan, earlier) {
    const last = earlier.at(-1);
    if (!last) return plan.continues && `Run ${plan.continues} is not a delegation of request ${plan.request}`;
    if (plan.continues !== String(last.id)) return `Request ${plan.request} was already delegated to ${last.url}`;
    if (!last.finished) return `The run to continue has not finished: ${last.url}`;
    return earlier.length > MAX_CONTINUATIONS &&
      `Request ${plan.request} was already continued ${MAX_CONTINUATIONS} times`;
  }

  // What the model reads about the request it resumes.
  #facts(delegations) {
    return {
      continuations_left: Math.max(0, MAX_CONTINUATIONS + 1 - delegations.length),
      delegations: delegations.map(({scenario, run, url}) => ({
        scenario: scenario.name, run_id: String(run.id), attempt: run.run_attempt, conclusion: run.conclusion, url,
      })),
    };
  }
}

module.exports = {RequestGate};
