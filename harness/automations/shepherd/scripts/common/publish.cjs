// Runs a Worker's script and uploads its progress file every minute that it changed. An artifact cannot be uploaded
// from inside a running step without the Artifact SDK, which exists only for JavaScript. Progress is only a view: a
// failed upload is a warning and never changes how the script ends.
const fs = require('node:fs');
const {spawn} = require('node:child_process');

module.exports = async ({context, core}, {command, group, directory, client, interval = 60000}) => {
  const log = `${directory}/events.jsonl`;
  fs.mkdirSync(directory, {recursive: true});
  fs.writeFileSync(log, '');
  let published = 0;
  let version = 0;
  const publish = async () => {
    const size = fs.statSync(log).size;
    if (!client || size === published) return;
    version += 1;
    try {
      await client.uploadArtifact(`progress-${context.runAttempt}-${group}-${version}`, [log], directory, {retentionDays: 1});
      published = size;
    } catch (error) {
      core.warning(`Progress was not published: ${error.message}`);
    }
  };

  // The script gets the job's environment without what the runner gives an action to authenticate with.
  const kept = Object.entries(process.env).filter(([name]) => !/^(ACTIONS_|INPUT_)/.test(name));
  const script = spawn('bash', ['-eo', 'pipefail', '-c', command],
    {stdio: 'inherit', env: {...Object.fromEntries(kept), SHEPHERD_PROGRESS: log}});
  for (const signal of ['SIGINT', 'SIGTERM']) process.on(signal, () => script.kill(signal));
  const timer = setInterval(publish, interval);
  const ended = await new Promise((resolve, reject) => {
    script.on('error', reject);
    script.on('close', (code, signal) => resolve(signal ?? code));
  });
  clearInterval(timer);
  await publish();
  if (ended !== 0) core.setFailed(`The Worker's script ended with ${ended}`);
};
