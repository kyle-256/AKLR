const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

const common = '../../automations/shepherd/scripts/common';
const {wake} = require(`${common}/wake.cjs`);
const admit = require(`${common}/admit.cjs`);
const preflight = require(`${common}/preflight.cjs`);

const USER = {login: 'writer', type: 'User'};
const BOT = {login: 'github-actions[bot]', type: 'Bot'};
const worker = (id, changes = {}) => ({id, display_title: 'Kernel campaign #42 (comment-7)', run_attempt: 1,
  path: '.github/workflows/kernel-campaign.yml', html_url: `https://run/${id}`, status: 'completed',
  conclusion: 'failure', actor: {type: 'Bot'}, ...changes});

// GitHub with these Worker runs. `refused` runs saved no plan; `commands` are accepted comments on #42.
function fixture(workers, {refused = [], unmet = [], commands = [], issueState = 'open', shepherds = []} = {}) {
  const failed = [];
  const actions = {
    listWorkflowRuns: () => {},
    listWorkflowRunArtifacts: () => {},
    getWorkflowRun: async ({run_id}) => ({data: worker(run_id)}),
    createWorkflowDispatch: async ({workflow_id, inputs}) => {
      assert.equal(workflow_id, 'shepherd.lock.yml');
      const id = 1000 + shepherds.length;
      shepherds.push({id, inputs, html_url: `https://run/${id}`, display_title: `Shepherd #${inputs.issue || 0} ` +
        `(${inputs.request}) resumes ${inputs.resume_run}-${inputs.resume_attempt}`});
    },
  };
  const issues = {listComments: () => {}, get: async () => ({data: {state: issueState}})};
  const reactions = {listForIssueComment: () => {}};
  const answer = new Map([
    [actions.listWorkflowRuns, ({workflow_id}) => workflow_id === 'shepherd.lock.yml' ? shepherds : workers],
    [actions.listWorkflowRunArtifacts, ({run_id}) => refused.includes(run_id) ? [] :
      [{name: `plan-${run_id}-1`}, {name: `report-${run_id}-1${unmet.includes(run_id) ? '-unmet' : ''}`}]],
    [issues.listComments, () => commands.map((body, id) => ({id, body, user: USER, created_at: 1, updated_at: 1}))],
    [reactions.listForIssueComment, () => [{content: '+1', user: BOT}]],
  ]);
  const github = {rest: {actions, issues, reactions}, paginate: async (method, params) => answer.get(method)(params)};
  const args = {github, context: {repo: {owner: 'o', repo: 'r'}, runId: 2000, actor: 'aklr-shepherd[bot]'},
    core: {setFailed: reason => failed.push(reason)}};
  return {args, shepherds, failed};
}

test('a failed delegation wakes Shepherd once per attempt', async () => {
  const run = worker(10);
  const f = fixture([run]);
  await wake(f.args);
  await wake(f.args);
  assert.deepEqual(f.shepherds.map(s => s.inputs),
    [{scenario: 'kernel', request: 'comment-7', issue: '42', resume_run: '10', resume_attempt: '1'}]);
  run.run_attempt = 2;
  await wake(f.args);
  assert.equal(f.shepherds.at(-1).inputs.resume_attempt, '2');
  assert.deepEqual(f.failed, []);
});

test('a delegation that leaves nothing to decide wakes nobody', async () => {
  const cases = {
    running: [[worker(10, {status: 'in_progress', conclusion: null})]],
    succeeded: [[worker(10, {conclusion: 'success'})]],
    paused: [[worker(10, {conclusion: 'cancelled'})]],
    'dispatched by a person': [[worker(10, {actor: USER})]],
    continued: [[worker(10), worker(11, {status: 'in_progress', conclusion: null})]],
    refused: [[worker(10)], {refused: [10]}],
    'cancelled after it failed': [[worker(10)], {commands: ['/shepherd cancel 10']}],
    'on a closed issue': [[worker(10)], {issueState: 'closed'}],
  };
  for (const [name, args] of Object.entries(cases)) {
    const f = fixture(...args);
    await wake(f.args);
    assert.deepEqual(f.shepherds, [], name);
  }
});

test('a successful delegation wakes Shepherd only when a target missed its goal', async () => {
  const f = fixture([worker(10, {conclusion: 'success'})], {unmet: [10]});
  await wake(f.args);
  await wake(f.args);
  assert.deepEqual(f.shepherds.map(s => s.inputs.resume_run), ['10']);
});

test('a refused repeat does not hide the delegation it repeated', async () => {
  const f = fixture([worker(10), worker(11)], {refused: [11]});
  await wake(f.args);
  assert.deepEqual(f.shepherds.map(s => s.inputs.resume_run), ['10']);
});

async function admitted(t, f, resumeRun = '', resumeAttempt = '') {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'shepherd-'));
  t.after(() => fs.rmSync(directory, {recursive: true}));
  const file = path.join(directory, 'delegations.json');
  await admit(f.args, {request: 'comment-7', resumeRun, resumeAttempt, file});
  return fs.existsSync(file) ? JSON.parse(fs.readFileSync(file)) : null;
}

test('a woken Shepherd learns the delegations and how many continuations are left', async t => {
  const f = fixture([worker(11), worker(10)]);
  const facts = await admitted(t, f, '11', '1');
  assert.deepEqual(f.failed, []);
  assert.equal(facts.continuations_left, 2);
  assert.deepEqual(facts.delegations.map(d => d.run_id), ['10', '11']);
});

test('Shepherd stops before the model for a repeated request and an outdated or repeated wake', async t => {
  const title = 'Shepherd #42 (comment-7) resumes 10-1';
  const cases = [
    [fixture([worker(10)]), [], /already delegated/],
    [fixture([worker(10, {run_attempt: 2})]), ['10', '1'], /not a current attempt/],
    [fixture([worker(10), worker(11)]), ['10', '1'], /run 11 is the latest/],
    [fixture([worker(10)], {shepherds: [{id: 1999, display_title: title}]}), ['10', '1'], /already woken/],
  ];
  for (const [f, resume, reason] of cases) {
    assert.equal(await admitted(t, f, ...resume), null);
    assert.equal(f.failed.length, 1);
    assert.match(f.failed[0], reason);
  }
  const fresh = fixture([]);
  await admitted(t, fresh);
  assert.deepEqual(fresh.failed, []);
});

test('preflight accepts only a bounded continuation of the latest finished delegation', async t => {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'shepherd-'));
  const before = process.cwd();
  process.chdir(directory);
  t.after(() => { process.chdir(before); fs.rmSync(directory, {recursive: true}); });
  const cases = [
    [[worker(10)], '10', null],
    [[worker(10), worker(11)], '10', /already delegated to https:\/\/run\/11/],
    [[], '10', /not a delegation/],
    [[worker(10, {status: 'in_progress'})], '10', /has not finished/],
    [[10, 11, 12].map(id => worker(id)), '12', null],
    [[10, 11, 12, 13].map(id => worker(id)), '13', /already continued 3 times/],
  ];
  for (const [workers, continues, reason] of cases) {
    const f = fixture(workers);
    fs.writeFileSync('plan.json', JSON.stringify({request: 'comment-7', issue: '42', deliver: false, continues}));
    await preflight(f.args);
    if (reason) assert.match(f.failed[0], reason);
    else assert.deepEqual(f.failed, []);
  }
});
