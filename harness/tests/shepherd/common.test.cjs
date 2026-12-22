const {test} = require('node:test');
const assert = require('node:assert/strict');

const common = '../../automations/shepherd/scripts/common/orchestration';
const {Shepherd, ScenarioRegistry} = require(`${common}/shepherd.cjs`);
const {Delegation, Delegations} = require(`${common}/delegations.cjs`);
const {Repository} = require(`${common}/repository.cjs`);

const repo = {owner: 'o', repo: 'r'};

// The shared code must serve a scenario it has never heard of.
const registry = new ScenarioRegistry({...require('../../automations/shepherd/scenarios.json'),
  example: {title: 'Example', workflow: 'example-worker'}});
const shepherd = tools => new Shepherd(tools, registry);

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

test('a title names one issue and one whole request', () => {
  const parse = title => Delegation.from(registry.named('example'), {display_title: title});
  for (const [title, issue, request] of [['Kernel campaign #42 (comment-77)', 42, 'comment-77'],
    ['Example #0 (run-5)', 0, 'run-5']]) {
    assert.deepEqual([parse(title).issue, parse(title).request], [issue, request]);
  }
  for (const title of ['Kernel campaign #42', 'Kernel campaign #42 (77)', 'Kernel campaign #42 (run-5) x']) {
    assert.equal(parse(title), null);
  }
});

test('a run belongs to the scenario of its workflow file', () => {
  assert.equal(registry.ofRun(RUNS['example-worker.yml'][0]).name, 'example');
  assert.equal(registry.ofRun({path: '.github/workflows/kernel-campaign.yml@refs/heads/main'}).name, 'kernel');
  assert.equal(registry.ofRun({path: '.github/workflows/ci.yaml'}), undefined);
});

test('finds the delegations of exactly the given request in every scenario', async () => {
  const {github} = fakeGithub();
  const found = await new Delegations(new Repository({github, context: {repo}}), registry).ofRequest('comment-77');
  assert.deepEqual(found.map(({scenario, run}) => [scenario.name, run.id]), [['example', 3]]);
});

test('the dashboard draws one comment per thread across scenarios', async () => {
  const {github, comments} = fakeGithub();
  const tools = {github, context: {repo}, core: {setFailed: assert.fail}};
  await shepherd(tools).followDashboard();
  await shepherd(tools).followDashboard();
  assert.equal(comments.length, 1);
  assert.equal(comments[0].issue_number, 42);
  assert.match(comments[0].body, /\| \[1\]\(https:\/\/run\/1\) \| Kernel optimization \| comment-7 \|/);
  assert.match(comments[0].body, /\| \[3\]\(https:\/\/run\/3\) \| Example \| comment-77 \|/);
  assert.doesNotMatch(comments[0].body, /run-5/);
});

test('a rerun updates its own conclusion and leaves the others alone', async () => {
  const {github, comments} = fakeGithub();
  for (const [runId, report] of [[12, 'first'], [123, 'other'], [12, 'second']]) {
    await shepherd({github, context: {repo, runId}}).recordConclusion({issue: 42, report});
  }
  assert.deepEqual(comments.map(c => c.body.split('\n')[1]), ['second', 'other']);
});

const command = (body, id = 9) => ({action: 'created', issue: {number: 42, body: ''}, comment: {id, body},
  sender: {login: 'writer'}, repository: {id: 1}});

test('a command starts a request in the scenario it names, or in none for Shepherd to clarify', async () => {
  for (const [body, scenario] of [['/shepherd example go', 'example'], ['/shepherd make it faster', ''],
    ['/shepherd constructor', '']]) {
    const {github, dispatched} = fakeGithub();
    await shepherd({github, context: {repo, runId: 5, payload: command(body)}}).acceptRequest();
    assert.deepEqual(dispatched.map(d => [d.workflow_id, d.inputs]),
      [['shepherd.lock.yml', {scenario, issue: '42', request: 'comment-9'}]]);
  }
});

test('a scenario label starts a request and other labels do not', async () => {
  for (const [name, count] of [['shepherd:example', 1], ['shepherd:running', 0]]) {
    const {github, dispatched} = fakeGithub();
    const payload = {action: 'labeled', label: {name}, issue: {number: 42, body: ''}, sender: {login: 'writer'}};
    await shepherd({github, context: {repo, runId: 5, payload}}).acceptRequest();
    assert.equal(dispatched.length, count);
    if (count) assert.equal(dispatched[0].inputs.request, 'run-5');
  }
});

test('people without write permission start nothing', async () => {
  const {github, dispatched} = fakeGithub({permission: 'read'});
  await shepherd({github, context: {repo, runId: 5, payload: command('/shepherd example')}}).acceptRequest();
  assert.deepEqual(dispatched, []);
});

async function failures(plan, {runId = 100, actor = 'writer', ...options} = {}) {
  const failed = [];
  const {github} = fakeGithub(options);
  await shepherd({github, context: {repo, runId, actor}, core: {setFailed: reason => failed.push(reason)}})
    .checkPlan({request: 'comment-1', issue: '42', deliver: false, continues: '', ...plan});
  return failed;
}

test('preflight passes a new request and refuses a repeated, closed or unauthorized one', async () => {
  assert.deepEqual(await failures({}), []);
  assert.match((await failures({request: 'comment-77'}))[0], /already delegated to https:\/\/run\/3/);
  assert.deepEqual(await failures({request: 'comment-77'}, {runId: 3}), [], 'a rerun is not a repeat');
  assert.match((await failures({}, {issueState: 'closed'}))[0], /closed/);
  assert.match((await failures({deliver: true}, {actor: 'aklr-shepherd[bot]'}))[0], /maintainer/);
});
