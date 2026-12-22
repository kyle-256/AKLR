// Applies people's commands to Worker runs. Run it only from the trusted main checkout.
const {RunCommands} = require('./commands.cjs');

// How a command ends: `applied`, `rejected` or `ignored`, and why.
class Verdict {
  constructor(result, reason, {reply = true} = {}) { Object.assign(this, {result, reason, reply}); }
  static applied(reason) { return new Verdict('applied', reason); }
  static rejected(reason, options) { return new Verdict('rejected', reason, options); }
  static ignored(reason) { return new Verdict('ignored', reason); }
}

class RunControl {
  constructor({repository, delegations, commands, context, core}) {
    Object.assign(this, {repository, delegations, commands, context, core});
    // Each action returns a verdict only when it was not applied.
    this.actions = {
      pause: (delegation, paused) => this.#pause(delegation, paused),
      resume: (delegation, paused) => this.#resume(delegation, paused),
      cancel: delegation => this.#cancel(delegation),
      retry: (delegation, paused) => this.#retry(delegation, paused),
    };
  }

  async apply() {
    this.#requireTrustedEvent();
    const {comment} = this.context.payload;
    if (await this.commands.wasHandled(comment)) {
      this.core.setOutput('result', 'ignored');
      return this.#summarize(`ignored comment ${comment.id}: it was already handled.`);
    }
    const command = RunCommands.parse(comment.body);
    await this.#finish(await this.#authorize(command) ?? await this.#execute(command), command);
  }

  #requireTrustedEvent() {
    const {eventName, ref, payload} = this.context;
    if (payload.repository.full_name !== this.repository.fullName || eventName !== 'issue_comment' ||
        payload.action !== 'created' || payload.repository.default_branch !== 'main' || ref !== 'refs/heads/main') {
      throw new Error('Shepherd control runs only for new issue or pull request comments, from trusted main.');
    }
  }

  // Why the comment may not control a run; null when it may.
  async #authorize(command) {
    const {comment, issue} = this.context.payload;
    if (comment.user.type !== 'User') return Verdict.rejected('only people may control runs.', {reply: false});
    if (!(await this.repository.canWrite(comment.user.login))) {
      return Verdict.rejected('controlling a run needs write permission.', {reply: false});
    }
    if (!command) return Verdict.rejected('use `/shepherd pause|resume|cancel|retry <run_id>`.');
    if (issue.pull_request && !(await this.repository.ownsPullRequest(issue.number))) {
      return Verdict.rejected('pull requests from forks cannot control runs.');
    }
    return null;
  }

  async #execute({action, runId}) {
    const {comment, issue} = this.context.payload;
    const delegation = await this.#delegationOnThisThread(runId);
    if (!delegation) return Verdict.rejected(`run ${runId} is not a main-branch Worker run for this issue.`);
    const {cancelled, paused} = await this.commands.stateOf(runId, issue.number, comment.id);
    if (cancelled) {
      const reason = `run ${runId} was cancelled; start a new request instead.`;
      return action === 'cancel' ? Verdict.ignored(reason) : Verdict.rejected(reason);
    }
    if (delegation.finished) {
      const later = (await this.delegations.ofRequest(delegation.request)).find(({id}) => id > delegation.id);
      if (later) {
        return Verdict.rejected(`run ${runId} was continued by run ${later.id}; control that one instead.`);
      }
    }
    try {
      return await this.actions[action](delegation, paused) ??
        Verdict.applied(`${action} run ${runId} at attempt ${delegation.run.run_attempt}.`);
    } catch (error) {
      return Verdict.rejected(`GitHub refused it (${error.status ?? 'error'}): ${error.message}`);
    }
  }

  async #delegationOnThisThread(runId) {
    const run = await this.repository.run(Number(runId));
    const delegation = run && this.delegations.of(run);
    const trusted = delegation && run.event === 'workflow_dispatch' && run.head_branch === 'main' &&
      run.repository?.full_name === this.repository.fullName &&
      run.head_repository?.full_name === this.repository.fullName;
    return trusted && delegation.issue === this.context.payload.issue.number ? delegation : null;
  }

  async #cancel({finished, run}) {
    if (!finished) await this.repository.cancel(run);
  }

  async #pause({finished, run}, paused) {
    if (paused) return Verdict.ignored(`run ${run.id} is already paused.`);
    if (finished) return Verdict.rejected(`run ${run.id} has finished; retry a failed run instead.`);
    await this.repository.cancel(run);
  }

  async #resume(delegation, paused) {
    if (!paused) return Verdict.rejected(`run ${delegation.id} is not paused.`);
    return this.#rerun(delegation);
  }

  async #retry(delegation, paused) {
    if (paused) return Verdict.rejected(`run ${delegation.id} is paused; resume it instead.`);
    return this.#rerun(delegation);
  }

  async #rerun({finished, run}) {
    if (!finished) return Verdict.rejected(`run ${run.id} is still ${run.status}; try again when it has stopped.`);
    if (run.conclusion === 'success') return Verdict.rejected(`run ${run.id} succeeded; nothing to rerun.`);
    await this.repository.rerunFailedJobs(run);
  }

  async #finish({result, reason, reply}, command) {
    const {comment, issue} = this.context.payload;
    this.core.setOutput('result', result);
    this.core.setOutput('command', command?.action ?? '');
    this.core.setOutput('run_id', command?.runId ?? '');
    await this.commands.markHandled(comment, result === 'applied');
    if (reply && result !== 'applied') {
      const subject = command ? `\`/shepherd ${command.action} ${command.runId}\`` : 'Shepherd control';
      await this.repository.comment(issue.number, `@${comment.user.login} ${subject} was ${result}: ${reason}`);
    }
    await this.#summarize(`${result}: ${reason}`);
  }

  async #summarize(text) { await this.core.summary.addRaw(`Shepherd control ${text}\n`).write(); }
}

module.exports = {RunControl};
