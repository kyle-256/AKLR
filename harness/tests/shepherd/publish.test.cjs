const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const {ProgressPublisher} = require('../../automations/shepherd/scripts/common/publish.cjs');

const REPORTER = path.resolve(__dirname, '../../automations/shepherd/scripts/common/progress.py');

async function run(t, command, {client, gap = 0, minutes = 1, issue = '42', dispatch = async () => {}} = {}) {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'shepherd-'));
  t.after(() => fs.rmSync(directory, {recursive: true}));
  const events = [];
  const messages = [];
  const working = process.cwd();
  process.chdir(directory);
  const store = {
    deleteArtifact: async name => { throw Object.assign(new Error(name), {name: 'ArtifactNotFoundError'}); },
    uploadArtifact: async (name, files) => { events.push([name, files.map(file => fs.readFileSync(file, 'utf8')).join()]); },
  };
  const createWorkflowDispatch = async request => {
    events.push(['notify', request.workflow_id, request.ref, request.inputs.issue]);
    await dispatch();
  };
  try {
    await new ProgressPublisher({
      github: {rest: {actions: {createWorkflowDispatch}}},
      context: {runAttempt: 2, repo: {owner: 'o', repo: 'r'}},
      core: {warning: m => messages.push(['warning', m]), setFailed: m => messages.push(['failed', m])},
    }, {group: '0', issue, directory, client: client === undefined ? store : client, gap, minutes}).run(command);
  } finally {
    process.chdir(working);
  }
  return {events, messages};
}

// What a script writes for the target `name`, and what is then published.
const line = name => JSON.stringify({target: name, stage: 'running', at: 'now'});
const say = name => `echo '${line(name)}' >> "$SHEPHERD_PROGRESS"`;
const NOTIFY = ['notify', 'shepherd-dashboard.yml', 'main', '42'];

test('each change is saved and then announced while the script runs', async t => {
  const {events, messages} = await run(t,
    `${say('one')}; sleep 0.5; ${say('two')}; sleep 0.5`);
  assert.deepEqual(events, [['progress-2-0-1', `${line('one')}\n`], NOTIFY, ['progress-2-0-2', `${line('one')}\n${line('two')}\n`], NOTIFY]);
  assert.deepEqual(messages, []);
});

test('changes in quick succession are published together, the last ones when the script ends', async t => {
  const {events} = await run(t,
    `${say('one')}; sleep 0.5; ${say('two')}; sleep 0.1; ${say('three')}; sleep 0.1`,
    {gap: 60000});
  assert.deepEqual(events, [['progress-2-0-1', `${line('one')}\n`], NOTIFY, ['progress-2-0-2', `${['one', 'two', 'three'].map(line).join('\n')}\n`], NOTIFY]);
});

test('a script of any language reports with the command', async t => {
  const {events} = await run(t, `python3 "${REPORTER}" stage gemm-a benchmarking`);
  const {at, ...event} = JSON.parse(events.at(-2)[1]);
  assert.ok(at);
  assert.deepEqual(event, {target: 'gemm-a', stage: 'benchmarking'});
});

test('nothing is announced without an issue or before the progress is saved', async t => {
  const report = say('one');
  assert.deepEqual((await run(t, report, {issue: ''})).events, [['progress-2-0-1', `${line('one')}\n`]]);
  const offline = {uploadArtifact: async () => { throw new Error('offline'); }};
  const {events, messages} = await run(t, report, {client: offline});
  assert.deepEqual(events, []);
  assert.ok(messages.length && messages.every(([kind]) => kind === 'warning'));
});

test('only the script fails the step', async t => {
  assert.deepEqual((await run(t, 'exit 3')).messages, [['failed', "The Worker's script ended with 3"]]);
  const refused = async () => { throw new Error('refused'); };
  const {messages} = await run(t, say('one'), {dispatch: refused});
  assert.deepEqual(messages, [['warning', 'Progress was not published: refused']]);
  assert.deepEqual((await run(t, say('one'), {client: null})).messages, []);
});

test('the script does not inherit the credentials of the action', async t => {
  Object.assign(process.env, {ACTIONS_RUNTIME_TOKEN: 'secret', 'INPUT_GITHUB-TOKEN': 'secret', KEPT: 'yes'});
  t.after(() => ['ACTIONS_RUNTIME_TOKEN', 'INPUT_GITHUB-TOKEN', 'KEPT'].forEach(name => delete process.env[name]));
  assert.deepEqual((await run(t, '[ "$KEPT" = yes ] && ! env | grep secret')).messages, []);
});

test('a line that is no event is left out and does not stop the others', async t => {
  const {events, messages} = await run(t, `echo garbage >> "$SHEPHERD_PROGRESS"; ${say('one')}`);
  assert.equal(events.at(-2)[1], `${line('one')}\n`);
  assert.ok(messages.length && messages.every(([kind]) => kind === 'warning'));
});

test('a script that exceeds its time fails the step, and its children end', async t => {
  const marker = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'shepherd-')), 'late');
  const {messages} = await run(t, `(sleep 2; touch ${marker}) & wait`, {minutes: 0.01});
  assert.deepEqual(messages, [['failed', "The Worker's script exceeded 0.01 minutes"]]);
  await new Promise(resolve => setTimeout(resolve, 2000));
  assert.ok(!fs.existsSync(marker));
});

test('results and checkpoints are saved while the script runs, before they are announced', async t => {
  const {events} = await run(t, `python3 "${REPORTER}" checkpoint gemm-a round-7; sleep 0.5; kill -9 $$`);
  assert.deepEqual(events.map(([name]) => name), ['result-0', 'progress-2-0-1', 'notify']);
  assert.equal(events[0][1], 'round-7');
});
