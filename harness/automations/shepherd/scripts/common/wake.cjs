const {listDelegations, delegationsOf, missedGoal} = require('./delegations.cjs');
const {commandedState} = require('./commands.cjs');

const SHEPHERD = 'shepherd.lock.yml';
// Shepherd's run-name ends with the Worker run and attempt it was woken for.
const WOKEN_FOR = / resumes ([1-9][0-9]*-[1-9][0-9]*)$/;

const noticeOf = run => `${run.id}-${run.run_attempt}`;

// The Shepherd runs that were woken, each as {notice, run}.
const listWakes = async ({github, context}, filter = {}) => {
  const runs = await github.paginate(github.rest.actions.listWorkflowRuns, {
    ...context.repo, workflow_id: SHEPHERD, branch: 'main', event: 'workflow_dispatch', per_page: 100, ...filter,
  });
  return runs.map(run => ({notice: WOKEN_FOR.exec(run.display_title)?.[1], run})).filter(({notice}) => notice);
};

// Why a delegation leaves Shepherd nothing to decide; empty when Shepherd has to decide.
const settledBecause = async ({request, issue, run}, tools) => {
  const {github, context} = tools;
  if (run.status !== 'completed') return 'it has not finished';
  if (run.conclusion === 'cancelled') return 'it was paused or cancelled';
  if (run.actor?.type !== 'Bot') return 'a person dispatched it and decides what follows';
  if (run.conclusion === 'success' && !(await missedGoal(run, tools))) return 'it met its goals';
  const last = (await delegationsOf(request, tools)).at(-1);
  if (last?.run.id !== run.id) return last ? `run ${last.run.id} is the latest delegation` : 'it was refused';
  if (issue) {
    const {data} = await github.rest.issues.get({...context.repo, issue_number: issue});
    if (data.state !== 'open') return `#${issue} is closed`;
    const {cancelled, paused} = await commandedState(run.id, issue, tools);
    if (cancelled || paused) return 'a person paused or cancelled it';
  }
  return '';
};

// Wakes Shepherd once for each recent Worker attempt that needs its decision. Every call reads all recent runs,
// so the scheduled one makes up for a lost event.
const wake = async ({github, context, core}) => {
  const tools = {github, context};
  const recent = {created: `>=${new Date(Date.now() - 7 * 86400000).toISOString()}`};
  const notified = new Set((await listWakes(tools, recent)).map(({notice}) => notice));
  for (const delegation of await listDelegations(tools, recent)) {
    const {scenario, issue, request, run} = delegation;
    if (notified.has(noticeOf(run))) continue;
    try {
      if (await settledBecause(delegation, tools)) continue;
      await github.rest.actions.createWorkflowDispatch({
        ...context.repo, workflow_id: SHEPHERD, ref: 'main',
        inputs: {
          scenario, request, issue: issue ? String(issue) : '',
          resume_run: String(run.id), resume_attempt: String(run.run_attempt),
        },
      });
    } catch (error) {
      core.setFailed(`Cannot wake Shepherd for run ${run.id}: ${error.message}`);
    }
  }
};

module.exports = {noticeOf, listWakes, settledBecause, wake};
