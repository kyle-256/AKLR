const {scenarios, listDelegations} = require('./delegations.cjs');

const MARKER = '<!-- aklr-shepherd-dashboard -->';

// One comment per issue or pull request, redrawn from the recent Worker runs of every scenario.
module.exports = async ({github, context, core}) => {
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
      const body = [MARKER, '### Shepherd · last 7 days', '',
        '| Run | Scenario | Request | Attempt | Commit | Status |', '|---|---|---|---|---|---|', ...rows, '',
        'Each finished run keeps its conclusion in a comment of its own on this thread.',
        'Use `/shepherd pause <run_id>`, `resume`, `cancel` or `retry` on this thread.'].join('\n');
      if (!prior) await issues.createComment({...thread, body});
      else if (body !== prior.body) await issues.updateComment({...context.repo, comment_id: prior.id, body});
    } catch (error) {
      core.setFailed(`Cannot refresh #${number}: ${error.message}`);
    }
  }
};
