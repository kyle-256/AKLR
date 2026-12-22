// Issue and same-repository pull request ChatOps for the Worker runs of every scenario. Run it only from the trusted main checkout.
const {COMMAND, botMarks, commandedState} = require('./commands.cjs');
const {parseTitle, scenarioOf, delegationsOf} = require('./delegations.cjs');

module.exports = async ({github, context, core}) => {
  const {comment, issue} = context.payload;
  const repository = `${context.repo.owner}/${context.repo.repo}`;
  if (context.payload.repository.full_name !== repository || context.eventName !== 'issue_comment' ||
      context.payload.action !== 'created' || context.payload.repository.default_branch !== 'main' ||
      context.ref !== 'refs/heads/main') {
    throw new Error('Shepherd control runs only for new issue or pull request comments, from trusted main.');
  }

  const finish = async (result, reason, {reply = true, action = '', runId = ''} = {}) => {
    core.setOutput('result', result);
    core.setOutput('command', action);
    core.setOutput('run_id', runId);
    await github.rest.reactions.createForIssueComment({...context.repo, comment_id: comment.id,
      content: result === 'applied' ? '+1' : '-1'});
    if (reply && result !== 'applied') {
      const subject = action ? `\`/shepherd ${action} ${runId}\`` : 'Shepherd control';
      await github.rest.issues.createComment({...context.repo, issue_number: issue.number,
        body: `@${comment.user.login} ${subject} was ${result}: ${reason}`});
    }
    await core.summary.addRaw(`Shepherd control ${result}: ${reason}\n`).write();
  };

  const handled = await botMarks(comment.id, {github, context});
  if (handled.includes('+1') || handled.includes('-1')) {
    core.setOutput('result', 'ignored');
    await core.summary.addRaw(`Shepherd control ignored comment ${comment.id}: it was already handled.\n`).write();
    return;
  }
  if (comment.user.type !== 'User') return finish('rejected', 'only people may control runs.', {reply: false});
  const {data: access} = await github.rest.repos.getCollaboratorPermissionLevel({
    ...context.repo, username: comment.user.login})
    .catch(error => { if (error.status === 404) return {data: {permission: 'none'}}; throw error; });
  if (!['admin', 'write'].includes(access.permission)) {
    return finish('rejected', 'controlling a run needs write permission.', {reply: false});
  }
  const parsed = COMMAND.exec(comment.body.trim());
  if (!parsed) return finish('rejected', 'use `/shepherd pause|resume|cancel|retry <run_id>`.');
  const [, action, runId] = parsed;
  const named = {action, runId};
  if (issue.pull_request) {
    const {data: pull} = await github.rest.pulls.get({...context.repo, pull_number: issue.number});
    if (pull.head.repo?.full_name !== repository) {
      return finish('rejected', 'pull requests from forks cannot control runs.', named);
    }
  }

  const run = await github.rest.actions.getWorkflowRun({...context.repo, run_id: Number(runId)})
    .then(response => response.data, error => { if (error.status === 404) return null; throw error; });
  if (!run || !scenarioOf(run) ||
      run.event !== 'workflow_dispatch' || run.head_branch !== 'main' ||
      run.repository?.full_name !== repository || run.head_repository?.full_name !== repository ||
      parseTitle(run.display_title)?.issue !== issue.number) {
    return finish('rejected', `run ${runId} is not a main-branch Worker run for this issue.`, named);
  }

  const {cancelled, paused} = await commandedState(runId, issue.number, {github, context}, comment.id);
  const finished = run.status === 'completed';
  const reject = reason => finish('rejected', reason, named);

  if (cancelled) {
    return finish(action === 'cancel' ? 'ignored' : 'rejected',
      `run ${runId} was cancelled; start a new request instead.`, named);
  }
  if (finished) {
    const later = (await delegationsOf(parseTitle(run.display_title).request, {github, context}))
      .find(delegation => delegation.run.id > run.id);
    if (later) return reject(`run ${runId} was continued by run ${later.run.id}; control that one instead.`);
  }
  try {
    if (action === 'cancel' && !finished) {
      await github.rest.actions.cancelWorkflowRun({...context.repo, run_id: run.id});
    }
    if (action === 'pause') {
      if (paused) return finish('ignored', `run ${runId} is already paused.`, named);
      if (finished) return reject(`run ${runId} has finished; retry a failed run instead.`);
      await github.rest.actions.cancelWorkflowRun({...context.repo, run_id: run.id});
    }
    if (action === 'resume' || action === 'retry') {
      if (action === 'resume' && !paused) return reject(`run ${runId} is not paused.`);
      if (action === 'retry' && paused) return reject(`run ${runId} is paused; resume it instead.`);
      if (!finished) return reject(`run ${runId} is still ${run.status}; try again when it has stopped.`);
      if (run.conclusion === 'success') return reject(`run ${runId} succeeded; nothing to rerun.`);
      await github.rest.actions.reRunWorkflowFailedJobs({...context.repo, run_id: run.id});
    }
  } catch (error) {
    return finish('rejected', `GitHub refused it (${error.status ?? 'error'}): ${error.message}`, named);
  }
  return finish('applied', `${action} run ${runId} at attempt ${run.run_attempt}.`, named);
};
