// One comment per issue or pull request, redrawn from the recent Worker runs of every scenario.
const MARKER = '<!-- aklr-shepherd-dashboard -->';

const table = (headings, rows) =>
  [headings, headings.map(() => '---'), ...rows].map(cells => `| ${cells.join(' | ')} |`);
const code = text => (text ? `\`${text}\`` : '-');

class Dashboard {
  constructor({repository, delegations, progress, core}) {
    Object.assign(this, {repository, delegations, progress, core});
  }

  // Refreshes every minute while a Worker runs. A run that Actions queued meanwhile, at the latest the next scheduled
  // one, takes over when this one reaches its limit.
  async follow({limit = 50 * 60000, interval = 60000} = {}) {
    const end = Date.now() + limit;
    while (await this.refresh() && Date.now() + interval < end) {
      await new Promise(resolve => { setTimeout(resolve, interval); });
    }
  }

  // Returns whether any of the runs is still active.
  async refresh() {
    const threads = new Map();
    const delegations = (await this.delegations.recent()).filter(({issue}) => issue);
    for (const delegation of delegations) {
      threads.set(delegation.issue, [...(threads.get(delegation.issue) ?? []), delegation]);
    }
    for (const [issue, onThread] of threads) {
      try {
        await this.repository.keepComment(issue, MARKER, await this.#draw(onThread));
      } catch (error) {
        this.core.setFailed(`Cannot refresh #${issue}: ${error.message}`);
      }
    }
    return delegations.some(({finished}) => !finished);
  }

  async #draw(delegations) {
    const runs = delegations.map(({scenario, request, run, url}) => [`[${run.id}](${url})`, scenario.title, request,
      run.run_attempt, code(run.head_sha.slice(0, 12)), run.conclusion || run.status]);
    const progress = [];
    for (const delegation of delegations.filter(({finished}) => !finished)) {
      progress.push(...await this.#drawProgress(delegation));
    }
    return ['### Shepherd · last 7 days', '',
      ...table(['Run', 'Scenario', 'Request', 'Attempt', 'Commit', 'Status'], runs), ...progress, '',
      'Each finished run keeps its conclusion in a comment of its own on this thread.',
      'Use `/shepherd pause <run_id>`, `resume`, `cancel` or `retry` on this thread.'].join('\n');
  }

  async #drawProgress({run}) {
    const targets = await this.progress.read(run);
    if (!targets.length) return [];
    const rows = targets.map(({id, stage, status, checkpoint, at}) => [id, code(status ?? stage), code(checkpoint), at]);
    return ['', `#### Run ${run.id}`, '', ...table(['Target', 'Now', 'Resume from', 'Reported (UTC)'], rows)];
  }
}

module.exports = {Dashboard};
