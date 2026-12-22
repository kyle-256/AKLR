const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const {ProgressPublisher} = require('../../automations/shepherd/scripts/common/publish.cjs');

const REPORTER = path.resolve(__dirname, '../../automations/shepherd/scripts/common/progress.py');

async function run(t, command, {client, gap = 0, issue = '42', dispatch = async () => {}} = {}) {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'shepherd-'));
  t.after(() => fs.rmSync(directory, {recursive: true}));
  const events = [];
  const messages = [];
  const store = {uploadArtifact: async (name, [file]) => { events.push([name, fs.readFileSync(file, 'utf8')]); }};
  const createWorkflowDispatch = async request => {
    events.push(['notify', request.workflow_id, request.ref, request.inputs.issue]);
    await dispatch();
  };
  await new ProgressPublisher({
    github: {rest: {actions: {createWorkflowDispatch}}},
    context: {runAttempt: 2, repo: {owner: 'o', repo: 'r'}},
    core: {warning: m => messages.push(['warning', m]), setFailed: m => messages.push(['failed', m])},
  }, {group: '0', issue, directory, client: client === undefined ? store : client, gap}).run(command);
  return {events, messages};
}

const NOTIFY = ['notify', 'shepherd-dashboard.yml', 'main', '42'];

test('each change is saved and then announced while the script runs', async t => {
  const {events, messages} = await run(t,
    'echo one >> "$SHEPHERD_PROGRESS"; sleep 0.5; echo two >> "$SHEPHERD_PROGRESS"; sleep 0.5');
  assert.deepEqual(events, [['progress-2-0-1', 'one\n'], NOTIFY, ['progress-2-0-2', 'one\ntwo\n'], NOTIFY]);
  assert.deepEqual(messages, []);
});

test('changes in quick succession are published together, the last ones when the script ends', async t => {
  const {events} = await run(t,
    'echo one >> "$SHEPHERD_PROGRESS"; sleep 0.5; for i in 2 3 4; do echo $i >> "$SHEPHERD_PROGRESS"; sleep 0.1; done',
    {gap: 60000});
  assert.deepEqual(events, [['progress-2-0-1', 'one\n'], NOTIFY, ['progress-2-0-2', 'one\n2\n3\n4\n'], NOTIFY]);
});

test('a script of any language reports with the command', async t => {
  const {events} = await run(t, `python3 "${REPORTER}" stage gemm-a benchmarking`);
  const {at, ...event} = JSON.parse(events.at(-2)[1]);
  assert.ok(at);
  assert.deepEqual(event, {target: 'gemm-a', stage: 'benchmarking'});
});

test('nothing is announced without an issue or before the progress is saved', async t => {
  const report = 'echo one >> "$SHEPHERD_PROGRESS"';
  assert.deepEqual((await run(t, report, {issue: ''})).events, [['progress-2-0-1', 'one\n']]);
  const offline = {uploadArtifact: async () => { throw new Error('offline'); }};
  const {events, messages} = await run(t, report, {client: offline});
  assert.deepEqual(events, []);
  assert.ok(messages.length && messages.every(([kind]) => kind === 'warning'));
});

test('only the script fails the step', async t => {
  assert.deepEqual((await run(t, 'exit 3')).messages, [['failed', "The Worker's script ended with 3"]]);
  const refused = async () => { throw new Error('refused'); };
  const {messages} = await run(t, 'echo one >> "$SHEPHERD_PROGRESS"', {dispatch: refused});
  assert.deepEqual(messages, [['warning', 'Progress was not published: refused']]);
  assert.deepEqual((await run(t, 'echo one >> "$SHEPHERD_PROGRESS"', {client: null})).messages, []);
});

test('the script does not inherit the credentials of the action', async t => {
  Object.assign(process.env, {ACTIONS_RUNTIME_TOKEN: 'secret', 'INPUT_GITHUB-TOKEN': 'secret', KEPT: 'yes'});
  t.after(() => ['ACTIONS_RUNTIME_TOKEN', 'INPUT_GITHUB-TOKEN', 'KEPT'].forEach(name => delete process.env[name]));
  assert.deepEqual((await run(t, '[ "$KEPT" = yes ] && ! env | grep secret')).messages, []);
});
