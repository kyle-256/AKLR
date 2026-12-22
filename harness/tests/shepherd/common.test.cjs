const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

const common = '../../automations/shepherd/scripts/common';
const {scenarios, parseTitle, scenarioOf, delegationsOf} = require(`${common}/delegations.cjs`);
const record = require(`${common}/record.cjs`);
const {refresh: dashboard} = require(`${common}/dashboard.cjs`);
const intake = require(`${common}/intake.cjs`);
const preflight = require(`${common}/preflight.cjs`);

const repo = {owner: 'o', repo: 'r'};

// The shared code must serve a scenario it has never heard of.
scenarios.example = {title: 'Example', workflow: 'example-worker'};

const workerRun = (id, workflow, title) => ({id, display_title: title, path: `.github/workflows/${workflow}.yml`,
  run_attempt: 1, html_url: `https://run/${id}`, head_sha: 'a'.repeat(40), status: 'completed', conclusion: 'success'});

const RUNS = {
  'kernel-campaign.yml': [workerRun(1, 'kernel-campaign', 'Kernel campaign #42 (comment-7)'),
    workerRun(2, 'kernel-campaign', 'Kernel campaign #0 (run-5)')],
  'example-worker.yml': [workerRun(3, 'example-worker', 'Example #42 (comment-77)')],
};

function fakeGithub({comments = [], permission = 'write', issueState = 'open'} = {}) {
  const dispatched = [];
  const issues = {
    listComments: () => {},
    get: async () => ({data: {state: issueState}}),
    createComment: async ({issue_number, body}) => {
      comments.push({id: comments.length + 1, issue_number, body, user: {login: 'github-actions[bot]'}});
    },
    updateComment: async ({comment_id, body}) => { comments.find(c => c.id === comment_id).body = body; },
  };
  const actions = {
    listWorkflowRuns: () => {},
    listWorkflowRunArtifacts: () => {},
    createWorkflowDispatch: async params => { dispatched.push(params); },
    getWorkflowRun: async ({run_id}) => ({data: Object.values(RUNS).flat().find(run => run.id === run_id) ??
      workerRun(run_id, 'example-worker', '')}),
  };
  const github = {
    rest: {issues, actions, repos: {getCollaboratorPermissionLevel: async () => ({data: {permission}})}},
    paginate: async (method, params) => method === actions.listWorkflowRuns ? RUNS[params.workflow_id] :
      method === actions.listWorkflowRunArtifacts ? [{name: `plan-${params.run_id}-1`}] : comments,
  };
  return {github, comments, dispatched};
}

function inTemporaryDirectory(t) {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'shepherd-'));
  const before = process.cwd();
  process.chdir(directory);
  t.after(() => { process.chdir(before); fs.rmSync(directory, {recursive: true}); });
}

test('a title names one issue and one whole request', () => {
  assert.deepEqual(parseTitle('Kernel campaign #42 (comment-77)'), {issue: 42, request: 'comment-77'});
  assert.deepEqual(parseTitle('Example #0 (run-5)'), {issue: 0, request: 'run-5'});
  for (const title of ['Kernel campaign #42', 'Kernel campaign #42 (77)', 'Kernel campaign #42 (run-5) x']) {
    assert.equal(parseTitle(title), null);
  }
});

test('a run belongs to the scenario of its workflow file', () => {
  assert.equal(scenarioOf(RUNS['example-worker.yml'][0]), 'example');
  assert.equal(scenarioOf({path: '.github/workflows/kernel-campaign.yml@refs/heads/main'}), 'kernel');
  assert.equal(scenarioOf({path: '.github/workflows/ci.yaml'}), undefined);
});

test('finds the delegations of exactly the given request in every scenario', async () => {
  const {github} = fakeGithub();
  const found = await delegationsOf('comment-77', {github, context: {repo}});
  assert.deepEqual(found.map(({scenario, run}) => [scenario, run.id]), [['example', 3]]);
});

test('the dashboard draws one comment per thread across scenarios', async () => {
  const {github, comments} = fakeGithub();
  const tools = {github, context: {repo}, core: {setFailed: assert.fail}};
  await dashboard(tools);
  await dashboard(tools);
  assert.equal(comments.length, 1);
  assert.equal(comments[0].issue_number, 42);
  assert.match(comments[0].body, /\| \[1\]\(https:\/\/run\/1\) \| Kernel optimization \| comment-7 \|/);
  assert.match(comments[0].body, /\| \[3\]\(https:\/\/run\/3\) \| Example \| comment-77 \|/);
  assert.doesNotMatch(comments[0].body, /run-5/);
});

test('a rerun updates its own conclusion and leaves the others alone', async t => {
  inTemporaryDirectory(t);
  process.env.ISSUE = '42';
  t.after(() => { delete process.env.ISSUE; });
  fs.mkdirSync('evidence');
  const {github, comments} = fakeGithub();
  for (const [runId, report] of [[12, 'first'], [123, 'other'], [12, 'second']]) {
    fs.writeFileSync('evidence/report.md', report);
    await record({github, context: {repo, runId}});
  }
  assert.deepEqual(comments.map(c => c.body.split('\n')[1]), ['second', 'other']);
});

const command = (body, id = 9) => ({action: 'created', issue: {number: 42, body: ''}, comment: {id, body},
  sender: {login: 'writer'}, repository: {id: 1}});

test('a command starts a request in the scenario it names, or in none for Shepherd to clarify', async () => {
  for (const [body, scenario] of [['/shepherd example go', 'example'], ['/shepherd make it faster', ''],
    ['/shepherd constructor', '']]) {
    const {github, dispatched} = fakeGithub();
    await intake({github, context: {repo, runId: 5, payload: command(body)}});
    assert.deepEqual(dispatched.map(d => [d.workflow_id, d.inputs]),
      [['shepherd.lock.yml', {scenario, issue: '42', request: 'comment-9'}]]);
  }
});

test('a scenario label starts a request and other labels do not', async () => {
  for (const [name, count] of [['shepherd:example', 1], ['shepherd:running', 0]]) {
    const {github, dispatched} = fakeGithub();
    const payload = {action: 'labeled', label: {name}, issue: {number: 42, body: ''}, sender: {login: 'writer'}};
    await intake({github, context: {repo, runId: 5, payload}});
    assert.equal(dispatched.length, count);
    if (count) assert.equal(dispatched[0].inputs.request, 'run-5');
  }
});

test('people without write permission start nothing', async () => {
  const {github, dispatched} = fakeGithub({permission: 'read'});
  await intake({github, context: {repo, runId: 5, payload: command('/shepherd example')}});
  assert.deepEqual(dispatched, []);
});

async function failures(t, plan, {runId = 100, actor = 'writer', ...options} = {}) {
  fs.writeFileSync('plan.json', JSON.stringify({request: 'comment-1', issue: '42', deliver: false, continues: '', ...plan}));
  const failed = [];
  const {github} = fakeGithub(options);
  await preflight({github, context: {repo, runId, actor}, core: {setFailed: reason => failed.push(reason)}});
  return failed;
}

test('preflight passes a new request and refuses a repeated, closed or unauthorized one', async t => {
  inTemporaryDirectory(t);
  assert.deepEqual(await failures(t, {}), []);
  assert.match((await failures(t, {request: 'comment-77'}))[0], /already delegated to https:\/\/run\/3/);
  assert.deepEqual(await failures(t, {request: 'comment-77'}, {runId: 3}), [], 'a rerun is not a repeat');
  assert.match((await failures(t, {}, {issueState: 'closed'}))[0], /closed/);
  assert.match((await failures(t, {deliver: true}, {actor: 'aklr-shepherd[bot]'}))[0], /maintainer/);
});
