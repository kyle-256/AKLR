// Runs a Worker's script and, while it runs, publishes what it reports through progress.py. Progress is only a view:
// a failure to publish is a warning and never changes how the script ends.
const fs = require('node:fs');
const path = require('node:path');
const {spawn} = require('node:child_process');
const {pathToFileURL} = require('node:url');
const {FILE, ProgressSnapshot} = require('./progress.cjs');

class ProgressPublisher {
  constructor({context, core}) { Object.assign(this, {context, core}); }

  // `directory` holds the Artifact SDK that actions/run installed and receives the progress files. `client` replaces
  // that SDK, null publishes nothing.
  async run({command, group, targetIds, directory, client, interval = 60000}) {
    Object.assign(this, {group, targetIds, directory, version: 0});
    this.client = client === undefined ? await this.#installedClient() : client;
    this.log = path.join(directory, 'events.jsonl');
    fs.mkdirSync(directory, {recursive: true});
    fs.writeFileSync(this.log, '');
    this.published = new ProgressSnapshot().toJson();
    const result = await this.#execute(command, interval);
    if (result !== 0) this.core.setFailed(`The Worker's script ended with ${result}`);
  }

  async #installedClient() {
    try {
      const entry = path.join(this.directory, 'node_modules/@actions/artifact/lib/artifact.js');
      return new (await import(pathToFileURL(entry))).DefaultArtifactClient();
    } catch (error) {
      this.core.warning(`The Artifact SDK is not available, so no progress is published: ${error.message}`);
      return null;
    }
  }

  // Returns the script's exit code, or the signal that ended it. The last snapshot is published before that.
  async #execute(command, interval) {
    const script = spawn('bash', ['-eo', 'pipefail', '-c', command], {stdio: 'inherit', env: this.#environment()});
    const forward = signal => script.kill(signal);
    process.on('SIGINT', forward);
    process.on('SIGTERM', forward);
    let running = true;
    const ended = new Promise((resolve, reject) => {
      script.on('error', reject);
      script.on('close', (code, signal) => resolve(signal ?? code));
    }).finally(() => { running = false; });
    try {
      while (running) {
        let timer;
        await Promise.race([ended, new Promise(resolve => { timer = setTimeout(resolve, interval); })]);
        clearTimeout(timer);
        await this.#publish();
      }
      return await ended;
    } finally {
      process.off('SIGINT', forward);
      process.off('SIGTERM', forward);
    }
  }

  // The job's environment without what the runner gives an action to authenticate with.
  #environment() {
    const kept = Object.entries(process.env).filter(([name]) => !/^(ACTIONS_|INPUT_)/.test(name));
    return {...Object.fromEntries(kept), SHEPHERD_PROGRESS: this.log};
  }

  async #publish() {
    if (!this.client) return;
    try {
      const snapshot = ProgressSnapshot.fromEvents(fs.readFileSync(this.log, 'utf8'), this.targetIds).toJson();
      if (snapshot === this.published) return;
      const file = path.join(this.directory, FILE);
      fs.writeFileSync(file, snapshot);
      this.version += 1;
      const {runId, runAttempt} = this.context;
      await this.client.uploadArtifact(`progress-${runId}-${runAttempt}-${this.group}-${this.version}`,
        [file], this.directory, {retentionDays: 1});
      this.published = snapshot;
    } catch (error) {
      this.core.warning(`Progress was not published: ${error.message}`);
    }
  }
}

module.exports = {ProgressPublisher};
