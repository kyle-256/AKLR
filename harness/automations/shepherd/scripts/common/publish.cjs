const fs = require('node:fs');
const path = require('node:path');
const {spawn} = require('node:child_process');
const {pathToFileURL} = require('node:url');
const {collect} = require('./snapshots.cjs');

// The Artifact SDK that actions/run installed; null when it could not.
const artifactClient = async directory => {
  const entry = path.join(directory, 'node_modules/@actions/artifact/lib/artifact.js');
  return fs.existsSync(entry) ? new (await import(pathToFileURL(entry))).DefaultArtifactClient() : null;
};

// The script gets the job's environment without what the runner gives an action to authenticate with.
const scriptEnvironment = progressFile => ({
  ...Object.fromEntries(Object.entries(process.env).filter(([name]) => !/^(ACTIONS_|INPUT_)/.test(name))),
  SHEPHERD_PROGRESS: progressFile,
});

// Runs a Worker's script and, while it runs, uploads a snapshot of its progress whenever that changed. Progress is
// only a view: a failure to publish is a warning and never changes how the script ends.
module.exports = async ({context, core}, {command, group, targetIds, directory, client, interval = 60000}) => {
  const log = path.join(directory, 'events.jsonl');
  const file = path.join(directory, 'progress.json');
  fs.mkdirSync(directory, {recursive: true});
  fs.writeFileSync(log, '');
  let published = JSON.stringify(collect('', targetIds));
  let version = 0;
  const publish = async () => {
    try {
      const snapshot = JSON.stringify(collect(fs.readFileSync(log, 'utf8'), targetIds));
      if (!client || snapshot === published) return;
      fs.writeFileSync(file, snapshot);
      version += 1;
      await client.uploadArtifact(`progress-${context.runId}-${context.runAttempt}-${group}-${version}`,
        [file], directory, {retentionDays: 1});
      published = snapshot;
    } catch (error) {
      core.warning(`Progress was not published: ${error.message}`);
    }
  };

  const script = spawn('bash', ['-eo', 'pipefail', '-c', command],
    {stdio: 'inherit', env: scriptEnvironment(log)});
  const forward = signal => script.kill(signal);
  process.on('SIGINT', forward);
  process.on('SIGTERM', forward);
  const ended = new Promise((resolve, reject) => {
    script.on('error', reject);
    script.on('close', (code, signal) => resolve(signal ?? code));
  });
  let running = true;
  const finished = ended.finally(() => { running = false; });
  while (running) {
    let timer;
    await Promise.race([finished, new Promise(resolve => { timer = setTimeout(resolve, interval); })]);
    clearTimeout(timer);
    await publish();
  }
  process.off('SIGINT', forward);
  process.off('SIGTERM', forward);
  const result = await finished;
  if (result !== 0) core.setFailed(`The Worker's script ended with ${result}`);
};
module.exports.artifactClient = artifactClient;
