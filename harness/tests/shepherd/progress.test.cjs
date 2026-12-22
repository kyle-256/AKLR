const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const {execFileSync} = require('node:child_process');

const common = '../../automations/shepherd/scripts/common/orchestration';
const {Shepherd} = require(`${common}/shepherd.cjs`);
const {ProgressSnapshot, ProgressReader} = require(`${common}/progress.cjs`);
const {Repository} = require(`${common}/repository.cjs`);

const AT = '2026-12-22T01:02:03Z';
const line = event => `${JSON.stringify({at: AT, ...event})}\n`;

function temporaryDirectory(t) {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'shepherd-'));
  t.after(() => fs.rmSync(directory, {recursive: true}));
  return directory;
}

test('a snapshot keeps the latest valid facts of the planned targets', () => {
  const lines = line({target: 'a', stage: 'preparing'}) + line({target: 'a', checkpoint: 'round-3'}) +
    line({target: 'a', stage: 'benchmarking'}) + line({target: 'other', stage: 'x'}) +
    line({target: 'a', stage: 'x` | [link](https://evil)'}) + '{"target": "a", "sta';
  assert.deepEqual(ProgressSnapshot.fromEvents(lines, ['a', 'b']).targets,
    {a: {stage: 'benchmarking', checkpoint: 'round-3', at: AT}});
});

async function publishing(t, command, {client, ...options} = {}) {
  const uploads = [];
  const messages = [];
  const store = {uploadArtifact: async (name, [file]) => { uploads.push([name, JSON.parse(fs.readFileSync(file))]); }};
  const tools = {context: {repo: {}, runId: 7, runAttempt: 2},
    core: {warning: m => messages.push(['warning', m]), setFailed: m => messages.push(['failed', m])}};
  await new Shepherd(tools).runScript({command, group: '0', targetIds: ['a'], directory: temporaryDirectory(t), interval: 20,
    client: client === undefined ? store : client, ...options});
  return {uploads, messages};
}

const report = stage => `echo '${line({target: 'a', stage}).trim()}' >> "$SHEPHERD_PROGRESS"`;

test('snapshots appear while the script runs, once per change, with the last one before it returns', async t => {
  const {uploads, messages} = await publishing(t, `${report('one')}; sleep 0.4; ${report('two')}`);
  assert.deepEqual(uploads.map(([name, snapshot]) => [name, snapshot.targets.a.stage]),
    [['progress-7-2-0-1', 'one'], ['progress-7-2-0-2', 'two']]);
  assert.deepEqual(messages, []);
});

test('the script fails the step by itself, and publishing never does', async t => {
  assert.deepEqual((await publishing(t, 'exit 3')).messages, [['failed', "The Worker's script ended with 3"]]);
  const broken = {uploadArtifact: async () => { throw new Error('offline'); }};
  const {messages} = await publishing(t, report('one'), {client: broken});
  assert.ok(messages.length && messages.every(([kind]) => kind === 'warning'));
  assert.deepEqual((await publishing(t, report('one'), {client: null})).messages, []);
});

test('the script does not inherit the credentials of the action', async t => {
  Object.assign(process.env, {ACTIONS_RUNTIME_TOKEN: 'secret', 'INPUT_GITHUB-TOKEN': 'secret', KEPT: 'yes'});
  t.after(() => ['ACTIONS_RUNTIME_TOKEN', 'INPUT_GITHUB-TOKEN', 'KEPT'].forEach(name => delete process.env[name]));
  const {messages} = await publishing(t, '[ "$KEPT" = yes ] && ! env | grep secret');
  assert.deepEqual(messages, []);
});

function zipped(t, snapshot) {
  const directory = temporaryDirectory(t);
  fs.writeFileSync(path.join(directory, 'progress.json'), JSON.stringify(snapshot));
  execFileSync('python3', ['-m', 'zipfile', '-c', 'p.zip', 'progress.json'], {cwd: directory});
  return fs.readFileSync(path.join(directory, 'p.zip'));
}

function fixture(t, run, snapshots) {
  const comments = [];
  const names = Object.keys(snapshots);
  const actions = {
    listWorkflowRuns: () => {},
    listWorkflowRunArtifacts: () => {},
    downloadArtifact: async ({artifact_id}) => ({data: zipped(t, snapshots[names[artifact_id]])}),
  };
  const issues = {
    listComments: () => {},
    createComment: async ({body}) => { comments.push({id: 1, body, user: {login: 'github-actions[bot]'}}); },
    updateComment: async ({body}) => { comments[0].body = body; },
  };
  const answer = new Map([
    [actions.listWorkflowRuns, () => [run]],
    [actions.listWorkflowRunArtifacts, () => names.map((name, id) => ({id, name}))],
    [issues.listComments, () => comments],
  ]);
  const github = {rest: {actions, issues}, paginate: async method => answer.get(method)()};
  return {comments, tools: {github, context: {repo: {owner: 'o', repo: 'r'}}, core: {setFailed: assert.fail}}};
}

const activeRun = () => ({id: 7, path: '.github/workflows/kernel-campaign.yml', run_attempt: 2, display_title: 'Kernel campaign #42 (comment-7)', status: 'in_progress',
  conclusion: null, html_url: 'https://run/7', head_sha: 'a'.repeat(40)});
const facts = (id, stage) => ({targets: {[id]: {stage, at: AT}}});

test('progress is read from the latest version of each group in the current attempt', async t => {
  const run = activeRun();
  const {tools} = fixture(t, run, {
    'progress-7-2-0-10': facts('a', 'new'), 'progress-7-2-0-9': facts('a', 'old'), 'progress-7-2-1-1': facts('b', 'first'),
    'progress-7-1-0-99': facts('a', 'last attempt'), 'plan-7-2': {}, 'progress-8-2-0-99': facts('a', 'other run'),
  });
  assert.deepEqual(await new ProgressReader(new Repository(tools)).read(run),
    [{id: 'a', stage: 'new', at: AT}, {id: 'b', stage: 'first', at: AT}]);
});

test('the dashboard shows progress while a run is active and drops it afterwards', async t => {
  const run = activeRun();
  const {tools, comments} = fixture(t, run, {'progress-7-2-0-1': {targets: {
    a: {stage: 'benchmarking', at: AT}, b: {stage: 'x` | y', at: AT}, '<b>': {stage: 'x', at: AT}}}});
  assert.equal(await new Shepherd(tools).dashboard.refresh(), true);
  assert.match(comments[0].body, /\| a \| `benchmarking` \| - \| 2026-12-22T01:02:03Z \|/);
  assert.match(comments[0].body, /\| b \| - \| - \|/);
  assert.doesNotMatch(comments[0].body, /<b>|x` \| y/);

  setTimeout(() => Object.assign(run, {status: 'completed', conclusion: 'success'}), 30);
  await new Shepherd(tools).followDashboard({limit: 5000, interval: 10});
  assert.doesNotMatch(comments[0].body, /benchmarking/);
});
