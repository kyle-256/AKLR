const scenarios = require('../../scenarios.json');

// How often Shepherd may continue one request before a person has to decide.
const MAX_CONTINUATIONS = 3;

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

const artifactNames = async (run, {github, context}) => {
  const artifacts = await github.paginate(github.rest.actions.listWorkflowRunArtifacts,
    {...context.repo, run_id: run.id, per_page: 100});
  return artifacts.map(({name}) => name);
};

// A run that preflight refused saved no plan and took no resources, so it delegated nothing.
const refused = async (run, tools) => run.status === 'completed' &&
  !(await artifactNames(run, tools)).some(name => name.startsWith(`plan-${run.id}-`));

// contract.py marks the report of an attempt in which a target finished or stopped without its goal.
const missedGoal = async (run, tools) =>
  (await artifactNames(run, tools)).includes(`report-${run.id}-${run.run_attempt}-unmet`);

// The delegations of one request, oldest first. Each one after the first continues the one before it.
const delegationsOf = async (request, tools) => {
  const delegations = [];
  for (const delegation of await listDelegations(tools)) {
    if (delegation.request === request && !(await refused(delegation.run, tools))) delegations.push(delegation);
  }
  return delegations.sort((a, b) => a.run.id - b.run.id);
};

module.exports = {MAX_CONTINUATIONS, scenarios, parseTitle, scenarioOf, listDelegations, delegationsOf, missedGoal};
