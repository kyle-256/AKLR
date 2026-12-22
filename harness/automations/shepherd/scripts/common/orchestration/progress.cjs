// What the targets of a running Worker last reported. A Worker job publishes it as `progress.json` in the artifact
// progress-<run_id>-<attempt>-<group>-<version>. Artifacts are immutable, so the highest version is the current one.
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const {execFileSync} = require('node:child_process');

const FILE = 'progress.json';
const NAME = /^progress-([1-9][0-9]*)-([1-9][0-9]*)-(0|[1-9][0-9]*)-([1-9][0-9]*)$/;
const TARGET = /^[a-z0-9][a-z0-9_-]{0,63}$/;
const TIME = /^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$/;
// The dashboard shows these texts as code in a table, so they hold nothing that could end either.
const TEXT = /^[A-Za-z0-9][A-Za-z0-9 ._:/@%+,()-]{0,79}$/;
const FACTS = ['stage', 'status', 'checkpoint'];

class ProgressSnapshot {
  // `targets` maps a target's id to its facts: `at` and any of FACTS.
  constructor(targets = {}) { this.targets = targets; }

  // From the event lines of progress.py. Lines that are incomplete or name another target are ignored.
  static fromEvents(lines, targetIds) {
    const snapshot = new ProgressSnapshot();
    for (const line of lines.split('\n')) {
      let event;
      try { event = JSON.parse(line); } catch { continue; }
      if (targetIds.includes(event?.target)) snapshot.#add(event.target, event);
    }
    return snapshot;
  }

  // From a published file. The Worker's job wrote it, so it is checked again where it is used.
  static fromJson(text) {
    const snapshot = new ProgressSnapshot();
    for (const [id, facts] of Object.entries(JSON.parse(text).targets)) {
      if (TARGET.test(id)) snapshot.#add(id, facts, {keepEmpty: true});
    }
    return snapshot;
  }

  toJson() { return JSON.stringify({targets: this.targets}); }

  #add(id, facts, {keepEmpty = false} = {}) {
    if (!TIME.test(facts.at)) return;
    const valid = FACTS.filter(name => typeof facts[name] === 'string' && TEXT.test(facts[name]));
    if (!valid.length && !keepEmpty) return;
    this.targets[id] = {...this.targets[id], ...Object.fromEntries(valid.map(name => [name, facts[name]])), at: facts.at};
  }
}

class ProgressReader {
  constructor(repository) { this.repository = repository; }

  // The targets of the run's current attempt that have reported, each as {id, stage, status, checkpoint, at}.
  async read(run) {
    const targets = [];
    for (const artifact of this.#latest(run, await this.repository.artifacts(run))) {
      const snapshot = ProgressSnapshot.fromJson(this.#unzip(await this.repository.download(artifact)));
      targets.push(...Object.entries(snapshot.targets).map(([id, facts]) => ({id, ...facts})));
    }
    return targets;
  }

  // The artifact with the highest version of each group, in the order of the groups.
  #latest(run, artifacts) {
    const latest = new Map();
    for (const artifact of artifacts) {
      const [, runId, attempt, group, version] = NAME.exec(artifact.name) ?? [];
      if (runId !== String(run.id) || attempt !== String(run.run_attempt)) continue;
      if (Number(version) > (latest.get(group)?.version ?? 0)) latest.set(group, {artifact, version: Number(version)});
    }
    return [...latest].sort(([a], [b]) => a - b).map(([, {artifact}]) => artifact);
  }

  #unzip(data) {
    const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'progress-'));
    try {
      const file = path.join(directory, 'progress.zip');
      fs.writeFileSync(file, Buffer.from(data));
      return execFileSync('unzip', ['-p', file, FILE], {encoding: 'utf8'});
    } finally {
      fs.rmSync(directory, {recursive: true});
    }
  }
}

module.exports = {FILE, ProgressSnapshot, ProgressReader};
