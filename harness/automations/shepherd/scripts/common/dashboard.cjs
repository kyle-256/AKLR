const {scenarios, listDelegations} = require('./delegations.cjs');
const {readProgress} = require('./snapshots.cjs');

const MARKER = '<!-- aklr-shepherd-dashboard -->';

const progressTable = (run, targets) => ['', `#### Run ${run.id}`, '',
  '| Target | Now | Resume from | Reported (UTC) |', '|---|---|---|---|',
  ...targets.map(({id, stage, status, checkpoint, at}) => {
    const now = status ?? stage;
    return `| ${id} | ${now ? `\`${now}\`` : '-'} | ${checkpoint ? `\`${checkpoint}\`` : '-'} | ${at} |`;
  })];

// One comment per issue or pull request, redrawn from the recent Worker runs of every scenario.
// Returns whether any of those runs is still active.
const refresh = async ({github, context, core}) => {
  const {issues} = github.rest;
  const since = new Date(Date.now() - 7 * 86400000).toISOString();
  const threads = new Map();
  for (const delegation of await listDelegations({github, context}, {created: `>=${since}`})) {
    if (!delegation.issue) continue;
    if (!threads.has(delegation.issue)) threads.set(delegation.issue, []);
    threads.get(delegation.issue).push(delegation);
  }
  for (const [number, delegations] of threads) {
    try {
      const thread = {...context.repo, issue_number: number};
      const comments = await github.paginate(issues.listComments, {...thread, per_page: 100});
      const prior = comments.find(c => c.user?.login === 'github-actions[bot]' && c.body.startsWith(MARKER));
      const rows = delegations.map(({scenario, request, run}) =>
        `| [${run.id}](${run.html_url}) | ${scenarios[scenario].title} | ${request} | ${run.run_attempt} ` +
        `| \`${run.head_sha.slice(0, 12)}\` | ${run.conclusion || run.status} |`);
      const progress = [];
      for (const {run} of delegations.filter(delegation => delegation.run.status !== 'completed')) {
        const targets = await readProgress(run, {github, context});
        if (targets.length) progress.push(...progressTable(run, targets));
      }
      const body = [MARKER, '### Shepherd · last 7 days', '',
        '| Run | Scenario | Request | Attempt | Commit | Status |', '|---|---|---|---|---|---|', ...rows, ...progress, '',
        'Each finished run keeps its conclusion in a comment of its own on this thread.',
        'Use `/shepherd pause <run_id>`, `resume`, `cancel` or `retry` on this thread.'].join('\n');
      if (!prior) await issues.createComment({...thread, body});
      else if (body !== prior.body) await issues.updateComment({...context.repo, comment_id: prior.id, body});
    } catch (error) {
      core.setFailed(`Cannot refresh #${number}: ${error.message}`);
    }
  }
  return [...threads.values()].flat().some(({run}) => run.status !== 'completed');
};

// Refreshes every minute while a Worker runs. A run that Actions queued meanwhile, at the latest the next scheduled
// one, takes over when this one reaches its limit.
const follow = async (tools, {limit = 50 * 60000, interval = 60000} = {}) => {
  const end = Date.now() + limit;
  while (await refresh(tools) && Date.now() + interval < end) {
    await new Promise(resolve => { setTimeout(resolve, interval); });
  }
};

module.exports = {refresh, follow};
