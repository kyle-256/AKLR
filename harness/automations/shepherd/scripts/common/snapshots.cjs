// A snapshot is what a Worker job last reported of its targets: `progress.json` in the artifact
// progress-<run_id>-<attempt>-<group>-<version>. Artifacts are immutable, so the highest version is the current one.
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const {execFileSync} = require('node:child_process');

const NAME = /^progress-([1-9][0-9]*)-([1-9][0-9]*)-(0|[1-9][0-9]*)-([1-9][0-9]*)$/;
const TARGET = /^[a-z0-9][a-z0-9_-]{0,63}$/;
const TIME = /^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$/;
// The dashboard shows these texts as code in a table, so they hold nothing that could end either.
const TEXT = /^[A-Za-z0-9][A-Za-z0-9 ._:/@%+,()-]{0,79}$/;
const isText = value => typeof value === 'string' && TEXT.test(value);
const FIELDS = ['stage', 'status', 'checkpoint'];

// The targets' latest facts from a job's event lines. Lines that are incomplete or name another target are ignored.
const collect = (lines, targetIds) => {
  const snapshot = {targets: {}};
  for (const line of lines.split('\n')) {
    let event;
    try { event = JSON.parse(line); } catch { continue; }
    if (!targetIds.includes(event?.target) || !TIME.test(event.at)) continue;
    for (const field of FIELDS) {
      if (isText(event[field])) {
        snapshot.targets[event.target] = {...snapshot.targets[event.target], [field]: event[field], at: event.at};
      }
    }
  }
  return snapshot;
};

const readZip = data => {
  const file = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'progress-')), 'progress.zip');
  try {
    fs.writeFileSync(file, Buffer.from(data));
    return JSON.parse(execFileSync('unzip', ['-p', file, 'progress.json'], {encoding: 'utf8'}));
  } finally {
    fs.rmSync(path.dirname(file), {recursive: true});
  }
};

// The targets of a run's current attempt that have reported, each as {id, stage, status, checkpoint, at}.
const readProgress = async (run, {github, context}, unzip = readZip) => {
  const artifacts = await github.paginate(github.rest.actions.listWorkflowRunArtifacts,
    {...context.repo, run_id: run.id, per_page: 100});
  const latest = new Map();
  for (const artifact of artifacts) {
    const [, runId, attempt, group, version] = NAME.exec(artifact.name) ?? [];
    if (runId !== String(run.id) || attempt !== String(run.run_attempt)) continue;
    if (Number(version) > (latest.get(group)?.version ?? 0)) latest.set(group, {id: artifact.id, version: Number(version)});
  }
  const targets = [];
  for (const group of [...latest.keys()].sort((a, b) => a - b)) {
    const {data} = await github.rest.actions.downloadArtifact(
      {...context.repo, artifact_id: latest.get(group).id, archive_format: 'zip'});
    for (const [id, facts] of Object.entries(unzip(data).targets)) {
      // The Worker's job wrote the snapshot, so it is checked again where it is used.
      if (!TARGET.test(id) || !TIME.test(facts.at)) continue;
      targets.push({id, at: facts.at,
        ...Object.fromEntries(FIELDS.filter(field => isText(facts[field])).map(field => [field, facts[field]]))});
    }
  }
  return targets;
};

module.exports = {collect, readProgress};
