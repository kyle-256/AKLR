const {scenarios} = require('./delegations.cjs');

// `/shepherd <scenario> ...` or the label `shepherd:<scenario>` starts a request. A command that names no known
// scenario still reaches Shepherd, which asks for what is missing.
module.exports = async ({github, context}) => {
  const {issue, comment, label, action, sender, repository} = context.payload;
  let scenario;
  if (action === 'labeled') {
    scenario = label.name.replace(/^shepherd:/, '');
    if (!Object.hasOwn(scenarios, scenario)) return;
  } else {
    const command = /^\/shepherd\s+(\S+)/.exec((comment ?? issue).body);
    if (!command) return;
    scenario = Object.hasOwn(scenarios, command[1]) ? command[1] : '';
  }
  const {data: access} = await github.rest.repos.getCollaboratorPermissionLevel({
    ...context.repo, username: sender.login});
  if (!['admin', 'write'].includes(access.permission)) return;
  if (issue.pull_request) {
    const {data: pull} = await github.rest.pulls.get({...context.repo, pull_number: issue.number});
    if (pull.head.repo?.id !== repository.id) return;
  }
  await github.rest.actions.createWorkflowDispatch({
    ...context.repo, workflow_id: 'shepherd.lock.yml', ref: 'main',
    inputs: {
      scenario,
      issue: String(issue.number),
      request: comment ? `comment-${comment.id}` : `run-${context.runId}`,
    },
  });
};
