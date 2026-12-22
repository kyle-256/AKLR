// Publishes what a Worker's script reports with ProgressReporter: at each change of the progress file the results and
// checkpoints so far and a snapshot of the progress are uploaded and, once they are saved, announced to the dashboard. If
// the machine is lost, a rerun starts from there. Changes in quick succession are published together.
// An artifact cannot be uploaded from inside a running step without the Artifact SDK, which exists only for JavaScript.
// Progress is only a view: a failure here is a warning and never changes how the script ends.
const fs = require('node:fs');
const path = require('node:path');
const {spawn} = require('node:child_process');

const DASHBOARD_WORKFLOW = 'shepherd-dashboard.yml';
const RESULTS = 'results';

// Whether a line is an event that ProgressReporter writes.
function isEvent(line) {
  try {
    const {target, at, ...facts} = JSON.parse(line);
    return /^[a-z0-9][a-z0-9_-]{0,63}$/.test(target) && typeof at === 'string' && Object.keys(facts).length === 1 &&
      typeof (facts.stage ?? facts.checkpoint) === 'string';
  } catch {
    return false;
  }
}

class ProgressPublisher {
  constructor({github, context, core}, {group, issue, directory, client, minutes, gap = 30000}) {
    Object.assign(this, {github, context, core, group, issue, directory, client, minutes, gap});
    this.log = `${directory}/reported.jsonl`;
    this.snapshot = `${directory}/events.jsonl`;
    this.publishedEvents = 0;
    this.version = 0;
    this.timer = null;
    this.lastStart = -Infinity;
    // Publications run one after the other.
    this.publishing = Promise.resolve();
  }

  // Runs the script for at most `minutes` and publishes meanwhile. A job's own time limit would end the run as cancelled,
  // like a person's cancel; this one fails it. `timeout` signals the script's children too. The script gets the job's environment and the progress file's path, but
  // not what the runner gives this action to authenticate with.
  async run(command) {
    fs.mkdirSync(this.directory, {recursive: true});
    fs.writeFileSync(this.log, '');
    const watcher = fs.watch(this.log, () => this.#schedule());
    const kept = Object.entries(process.env).filter(([name]) => !/^(ACTIONS_|INPUT_)/.test(name));
    const script = spawn('timeout', ['--kill-after=60', `${this.minutes}m`, 'bash', '-eo', 'pipefail', '-c', command],
      {stdio: 'inherit', env: {...Object.fromEntries(kept), SHEPHERD_PROGRESS: this.log,
        SHEPHERD_CHECKPOINTS: path.resolve(RESULTS, 'checkpoints'),
        SHEPHERD_EARLIER_CHECKPOINTS: path.resolve('checkpoints')}});
    for (const signal of ['SIGINT', 'SIGTERM']) process.on(signal, () => script.kill(signal));
    try {
      const ended = await new Promise((resolve, reject) => {
        script.on('error', reject);
        script.on('close', (code, signal) => resolve(signal ?? code));
      });
      if (ended === 124) this.core.setFailed(`The Worker's script exceeded ${this.minutes} minutes`);
      else if (ended !== 0) this.core.setFailed(`The Worker's script ended with ${ended}`);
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
    const reported = fs.readFileSync(this.log, 'utf8');
    // The last line may still be being written.
    const lines = reported.slice(0, reported.lastIndexOf('\n') + 1).split('\n').slice(0, -1);
    const events = lines.filter(isEvent);
    if (events.length < lines.length) this.core.warning(`${lines.length - events.length} progress lines are no events`);
    if (!this.client || events.length === this.publishedEvents) return;
    fs.writeFileSync(this.snapshot, events.map(event => `${event}\n`).join(''));
    await this.#saveResults();
    this.version += 1;
    const name = `progress-${this.context.runAttempt}-${this.group}-${this.version}`;
    await this.client.uploadArtifact(name, [this.snapshot], this.directory, {retentionDays: 30});
    this.publishedEvents = events.length;
    if (!this.issue) return;
    await this.github.rest.actions.createWorkflowDispatch({
      ...this.context.repo, workflow_id: DASHBOARD_WORKFLOW, ref: 'main', inputs: {issue: this.issue},
    });
  }

  // Replaces the artifact that actions/run restores in a rerun.
  async #saveResults() {
    const files = fs.existsSync(RESULTS) ? fs.readdirSync(RESULTS, {recursive: true})
      .map(name => path.join(RESULTS, name)).filter(file => fs.statSync(file).isFile()) : [];
    if (!files.length) return;
    const name = `result-${this.group}`;
    await this.client.deleteArtifact(name).catch(error => {
      if (error.name !== 'ArtifactNotFoundError') throw error;
    });
    await this.client.uploadArtifact(name, files, RESULTS);
  }
}

module.exports = {ProgressPublisher};
