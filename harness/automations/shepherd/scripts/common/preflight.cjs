const fs = require('node:fs');
const {MAX_CONTINUATIONS, delegationsOf, scenarioOf} = require('./delegations.cjs');

// Why a plan may not follow the request's earlier delegations; empty when it may.
const refusal = (plan, earlier) => {
  const last = earlier.at(-1)?.run;
  if (!last) return plan.continues && `Run ${plan.continues} is not a delegation of request ${plan.request}`;
  if (plan.continues !== String(last.id)) return `Request ${plan.request} was already delegated to ${last.html_url}`;
  if (last.status !== 'completed') return `The run to continue has not finished: ${last.html_url}`;
  return earlier.length > MAX_CONTINUATIONS &&
    `Request ${plan.request} was already continued ${MAX_CONTINUATIONS} times`;
};

// Checks a saved plan before its Worker takes resources.
module.exports = async ({github, context, core}) => {
  const plan = JSON.parse(fs.readFileSync('plan.json', 'utf8'));
  if (plan.deliver && context.actor.endsWith('[bot]')) core.setFailed('Delivery needs a maintainer dispatch');
  if (plan.issue) {
    const {data: issue} = await github.rest.issues.get({...context.repo, issue_number: Number(plan.issue)});
    if (issue.state !== 'open') core.setFailed(`Issue #${plan.issue} is closed`);
  }
  const {data: current} = await github.rest.actions.getWorkflowRun({...context.repo, run_id: context.runId});
  if (!scenarioOf(current)) {
    return core.setFailed(`${current.path} is not the workflow of a scenario in scenarios.json`);
  }
  const delegations = await delegationsOf(plan.request, {github, context});
  const reason = refusal(plan, delegations.filter(({run}) => run.id < context.runId));
  if (reason) core.setFailed(reason);
};
