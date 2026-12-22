const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

const scripts = '../../automations/shepherd/scripts';
const {parseTitle, campaignsOf} = require(`${scripts}/kernel-campaigns.cjs`);
const record = require(`${scripts}/kernel-record.cjs`);
const dashboard = require(`${scripts}/kernel-dashboard.cjs`);

const repo = {owner: 'o', repo: 'r'};

test('a title names one issue and one whole request', () => {
  assert.deepEqual(parseTitle('Kernel campaign #42 (comment-77)'), {issue: 42, request: 'comment-77'});
  assert.deepEqual(parseTitle('Kernel campaign #0 (run-5)'), {issue: 0, request: 'run-5'});
  for (const title of ['Kernel campaign #42', 'Kernel campaign #42 (77)', 'Kernel campaign #42 (run-5) x']) {
    assert.equal(parseTitle(title), null);
  }
});

test('finds the campaigns of exactly the given request', async () => {
  const listWorkflowRuns = () => {};
  const runs = ['comment-7', 'comment-77', 'run-77']
    .map((request, index) => ({id: index + 1, display_title: `Kernel campaign #42 (${request})`}));
  const github = {rest: {actions: {listWorkflowRuns}}, paginate: async method => {
    assert.equal(method, listWorkflowRuns);
    return runs;
  }};
  const found = await campaignsOf('comment-77', {github, context: {repo}});
  assert.deepEqual(found.map(run => run.id), [2]);
});

function thread() {
  const comments = [];
  const issues = {
    listComments: () => {},
    createComment: async ({issue_number, body}) => {
      comments.push({id: comments.length + 1, issue_number, body, user: {login: 'github-actions[bot]'}});
    },
    updateComment: async ({comment_id, body}) => { comments.find(c => c.id === comment_id).body = body; },
  };
  return {comments, issues};
}

test('a rerun updates its campaign conclusion and leaves other campaigns alone', async t => {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'record-'));
  const before = process.cwd();
  process.chdir(directory);
  process.env.ISSUE = '42';
  t.after(() => { process.chdir(before); delete process.env.ISSUE; fs.rmSync(directory, {recursive: true}); });
  fs.mkdirSync('evidence');
  const {comments, issues} = thread();
  const github = {rest: {issues}, paginate: async () => comments};
  for (const [runId, report] of [[12, 'first'], [123, 'other'], [12, 'second']]) {
    fs.writeFileSync('evidence/report.md', report);
    await record({github, context: {repo, runId}});
  }
  assert.deepEqual(comments.map(c => c.body.split('\n')[1]), ['second', 'other']);
  assert.ok(comments.every(c => c.issue_number === 42));
});

test('the dashboard shows each campaign with its request and skips campaigns without an issue', async () => {
  const run = (id, title) => ({id, display_title: title, head_repository: {full_name: 'o/r'}, run_attempt: 1,
    html_url: `https://run/${id}`, head_sha: 'a'.repeat(40), status: 'completed', conclusion: 'success'});
  const {comments, issues} = thread();
  const listWorkflowRuns = () => {};
  const runs = [run(1, 'Kernel campaign #42 (comment-77)'), run(2, 'Kernel campaign #0 (run-5)')];
  const github = {rest: {issues, actions: {listWorkflowRuns}},
    paginate: async method => method === listWorkflowRuns ? runs : comments};
  await dashboard({github, context: {repo}, core: {setFailed: assert.fail}});
  assert.equal(comments.length, 1);
  assert.equal(comments[0].issue_number, 42);
  assert.match(comments[0].body, /\| \[1\]\(https:\/\/run\/1\) \| comment-77 \|/);
});
