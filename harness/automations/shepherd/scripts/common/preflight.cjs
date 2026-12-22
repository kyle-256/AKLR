const fs = require('node:fs');
const {delegationsOf, scenarioOf} = require('./delegations.cjs');

// Checks a saved plan before its Worker takes resources.
module.exports = async ({github, context, core}) => {
  const plan = JSON.parse(fs.readFileSync('plan.json', 'utf8'));
  if (plan.deliver && context.actor.endsWith('[bot]')) core.setFailed('Delivery needs a maintainer dispatch');
  if (plan.issue) {
    const {data: issue} = await github.rest.issues.get({...context.repo, issue_number: Number(plan.issue)});
    if (issue.state !== 'open') core.setFailed(`Issue #${plan.issue} is closed`);
  }
  const {data: current} = await github.rest.actions.getWorkflowRun({...context.repo, run_id: context.runId});
  const scenario = scenarioOf(current);
  if (!scenario) return core.setFailed(`${current.path} is not the workflow of a scenario in scenarios.json`);
  const earlier = (await delegationsOf(plan.request, {github, context}))
    .find(delegation => delegation.scenario === scenario && delegation.run.id < context.runId);
  if (earlier) core.setFailed(`Request ${plan.request} was already delegated to ${earlier.run.html_url}`);
};
