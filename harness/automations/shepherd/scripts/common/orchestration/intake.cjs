// `/shepherd <scenario> ...` or the label `shepherd:<scenario>` starts a request.
const {SHEPHERD_WORKFLOW} = require('./waker.cjs');

class RequestIntake {
  constructor({repository, registry, context}) { Object.assign(this, {repository, registry, context}); }

  async accept() {
    const {issue, comment, sender} = this.context.payload;
    const scenario = this.#requestedScenario();
    if (scenario === null || !(await this.repository.canWrite(sender.login))) return;
    if (issue.pull_request && !(await this.repository.ownsPullRequest(issue.number))) return;
    await this.repository.dispatch(SHEPHERD_WORKFLOW, {
      scenario,
      issue: String(issue.number),
      request: comment ? `comment-${comment.id}` : `run-${this.context.runId}`,
    });
  }

  // The scenario's name; null when the event requests nothing. A command that names no known scenario gives an empty
  // name: it still reaches Shepherd, which asks for what is missing.
  #requestedScenario() {
    const {action, label, issue, comment} = this.context.payload;
    if (action === 'labeled') return this.registry.named(label.name.replace(/^shepherd:/, ''))?.name ?? null;
    const command = /^\/shepherd\s+(\S+)/.exec((comment ?? issue).body);
    return command && (this.registry.named(command[1])?.name ?? '');
  }
}

module.exports = {RequestIntake};
