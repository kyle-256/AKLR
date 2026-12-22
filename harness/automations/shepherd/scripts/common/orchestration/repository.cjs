// The GitHub operations the orchestration needs, on the repository the workflow runs in.
const BOT = 'github-actions[bot]';
const MISSING = 404;

const orWhenMissing = fallback => error => {
  if (error.status === MISSING) return fallback;
  throw error;
};

class Repository {
  constructor({github, context}) {
    this.github = github;
    this.repo = context.repo;
    this.fullName = `${context.repo.owner}/${context.repo.repo}`;
  }

  // Workflow runs

  // The runs of a workflow file that were dispatched on main.
  dispatchedRuns(workflow, filter = {}) {
    return this.#all(this.github.rest.actions.listWorkflowRuns,
      {workflow_id: workflow, branch: 'main', event: 'workflow_dispatch', ...filter});
  }

  // The run, or null when there is none.
  async run(id) {
    return this.github.rest.actions.getWorkflowRun({...this.repo, run_id: id})
      .then(({data}) => data, orWhenMissing(null));
  }

  async dispatch(workflow, inputs) {
    await this.github.rest.actions.createWorkflowDispatch({...this.repo, workflow_id: workflow, ref: 'main', inputs});
  }

  async cancel(run) {
    await this.github.rest.actions.cancelWorkflowRun({...this.repo, run_id: run.id});
  }

  async rerunFailedJobs(run) {
    await this.github.rest.actions.reRunWorkflowFailedJobs({...this.repo, run_id: run.id});
  }

  artifacts(run) {
    return this.#all(this.github.rest.actions.listWorkflowRunArtifacts, {run_id: run.id});
  }

  // The artifact's zip file.
  async download(artifact) {
    const {data} = await this.github.rest.actions.downloadArtifact(
      {...this.repo, artifact_id: artifact.id, archive_format: 'zip'});
    return data;
  }

  // Issues and pull requests

  async isOpen(issue) {
    const {data} = await this.github.rest.issues.get({...this.repo, issue_number: issue});
    return data.state === 'open';
  }

  // Whether the pull request's branch is in this repository and not in a fork.
  async ownsPullRequest(number) {
    const {data} = await this.github.rest.pulls.get({...this.repo, pull_number: number});
    return data.head.repo?.full_name === this.fullName;
  }

  comments(issue) {
    return this.#all(this.github.rest.issues.listComments, {issue_number: issue});
  }

  async comment(issue, body) {
    await this.github.rest.issues.createComment({...this.repo, issue_number: issue, body});
  }

  // Keeps one comment of the workflows on the thread: the one that starts with `marker`.
  async keepComment(issue, marker, text) {
    const body = `${marker}\n${text}`;
    const prior = (await this.comments(issue)).find(c => c.user?.login === BOT && c.body.startsWith(marker));
    if (!prior) return this.comment(issue, body);
    if (body !== prior.body) await this.github.rest.issues.updateComment({...this.repo, comment_id: prior.id, body});
  }

  // The reactions the workflows left on a comment.
  async ownReactions(commentId) {
    const reactions = await this.#all(this.github.rest.reactions.listForIssueComment, {comment_id: commentId});
    return reactions.filter(r => r.user?.login === BOT && r.user?.type === 'Bot').map(r => r.content);
  }

  async react(commentId, content) {
    await this.github.rest.reactions.createForIssueComment({...this.repo, comment_id: commentId, content});
  }

  // People

  async canWrite(username) {
    const permission = await this.github.rest.repos.getCollaboratorPermissionLevel({...this.repo, username})
      .then(({data}) => data.permission, orWhenMissing('none'));
    return ['admin', 'write'].includes(permission);
  }

  #all(method, parameters) {
    return this.github.paginate(method, {...this.repo, per_page: 100, ...parameters});
  }
}

module.exports = {Repository};
