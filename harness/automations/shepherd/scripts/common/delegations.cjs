const scenarios = require('../../scenarios.json');

// Every Worker workflow's run-name is "<name> #<issue, or 0> (<request>)".
const TITLE = /^[^#]+ #(0|[1-9][0-9]{0,9}) \(((?:comment|run)-[1-9][0-9]{0,18})\)$/;

const parseTitle = title => {
  const match = TITLE.exec(title);
  return match && {issue: Number(match[1]), request: match[2]};
};

// The scenario whose Worker workflow the run belongs to, if any.
const scenarioOf = run => Object.keys(scenarios)
  .find(name => run.path?.split('@')[0] === `.github/workflows/${scenarios[name].workflow}.yml`);

// The Worker runs of every scenario on main, each as {scenario, issue, request, run}.
const listDelegations = async ({github, context}, filter = {}) => {
  const delegations = [];
  for (const [scenario, {workflow}] of Object.entries(scenarios)) {
    const runs = await github.paginate(github.rest.actions.listWorkflowRuns, {
      ...context.repo, workflow_id: `${workflow}.yml`, branch: 'main', event: 'workflow_dispatch', per_page: 100,
      ...filter,
    });
    for (const run of runs) {
      const title = parseTitle(run.display_title);
      if (title) delegations.push({scenario, ...title, run});
    }
  }
  return delegations;
};

const delegationsOf = async (request, tools) =>
  (await listDelegations(tools)).filter(delegation => delegation.request === request);

module.exports = {scenarios, parseTitle, scenarioOf, listDelegations, delegationsOf};
