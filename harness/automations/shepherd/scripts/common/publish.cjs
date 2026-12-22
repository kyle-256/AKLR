// Publishes what a Worker's script reports with ProgressReporter: each change of the progress file is uploaded as a
// snapshot and, once that is saved, announced to the dashboard. Changes in quick succession are published together.
// An artifact cannot be uploaded from inside a running step without the Artifact SDK, which exists only for JavaScript.
// Progress is only a view: a failure here is a warning and never changes how the script ends.
const fs = require('node:fs');
const {spawn} = require('node:child_process');

const DASHBOARD_WORKFLOW = 'shepherd-dashboard.yml';

class ProgressPublisher {
  constructor({github, context, core}, {group, issue, directory, client, gap = 30000}) {
    Object.assign(this, {github, context, core, group, issue, directory, client, gap});
    this.log = `${directory}/events.jsonl`;
    this.publishedSize = 0;
    this.version = 0;
    this.timer = null;
    this.lastStart = -Infinity;
    // Publications run one after the other.
    this.publishing = Promise.resolve();
  }

  // Runs the script and publishes meanwhile. The script gets the job's environment and the progress file's path, but
  // not what the runner gives this action to authenticate with.
  async run(command) {
    fs.mkdirSync(this.directory, {recursive: true});
    fs.writeFileSync(this.log, '');
    const watcher = fs.watch(this.log, () => this.#schedule());
    const kept = Object.entries(process.env).filter(([name]) => !/^(ACTIONS_|INPUT_)/.test(name));
    const script = spawn('bash', ['-eo', 'pipefail', '-c', command],
      {stdio: 'inherit', env: {...Object.fromEntries(kept), SHEPHERD_PROGRESS: this.log}});
    for (const signal of ['SIGINT', 'SIGTERM']) process.on(signal, () => script.kill(signal));
    try {
      const ended = await new Promise((resolve, reject) => {
        script.on('error', reject);
        script.on('close', (code, signal) => resolve(signal ?? code));
      });
      if (ended !== 0) this.core.setFailed(`The Worker's script ended with ${ended}`);
    } finally {
      watcher.close();
      clearTimeout(this.timer);
      await this.#publish();
    }
  }

  // Publishes at once, or when `gap` has passed since the last publication started.
  #schedule() {
    if (this.timer) return;
    this.timer = setTimeout(() => {
      this.timer = null;
      this.#publish();
    }, Math.max(0, this.lastStart + this.gap - Date.now()));
  }

  #publish() {
    this.lastStart = Date.now();
    this.publishing = this.publishing.then(() => this.#publishChange())
      .catch(error => this.core.warning(`Progress was not published: ${error.message}`));
    return this.publishing;
  }

  async #publishChange() {
    const size = fs.statSync(this.log).size;
    if (!this.client || size === this.publishedSize) return;
    this.version += 1;
    const name = `progress-${this.context.runAttempt}-${this.group}-${this.version}`;
    await this.client.uploadArtifact(name, [this.log], this.directory, {retentionDays: 1});
    this.publishedSize = size;
    if (!this.issue) return;
    await this.github.rest.actions.createWorkflowDispatch({
      ...this.context.repo, workflow_id: DASHBOARD_WORKFLOW, ref: 'main', inputs: {issue: this.issue},
    });
  }
}

module.exports = {ProgressPublisher};
