const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const publish = require('../../automations/shepherd/scripts/common/publish.cjs');

async function run(t, command, client) {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'shepherd-'));
  t.after(() => fs.rmSync(directory, {recursive: true}));
  const uploads = [];
  const messages = [];
  const store = {uploadArtifact: async (name, [file]) => { uploads.push([name, fs.readFileSync(file, 'utf8')]); }};
  await publish({context: {runAttempt: 2},
    core: {warning: m => messages.push(['warning', m]), setFailed: m => messages.push(['failed', m])}},
  {command, group: '0', directory, client: client === undefined ? store : client, interval: 20});
  return {uploads, messages};
}

test('progress is uploaded while the script runs, once per change, and at its end', async t => {
  const {uploads, messages} = await run(t,
    'echo one >> "$SHEPHERD_PROGRESS"; sleep 0.4; echo two >> "$SHEPHERD_PROGRESS"');
  assert.deepEqual(uploads, [['progress-2-0-1', 'one\n'], ['progress-2-0-2', 'one\ntwo\n']]);
  assert.deepEqual(messages, []);
});

test('the script fails the step by itself, and publishing never does', async t => {
  assert.deepEqual((await run(t, 'exit 3')).messages, [['failed', "The Worker's script ended with 3"]]);
  const offline = {uploadArtifact: async () => { throw new Error('offline'); }};
  const {messages} = await run(t, 'echo one >> "$SHEPHERD_PROGRESS"', offline);
  assert.ok(messages.length && messages.every(([kind]) => kind === 'warning'));
  assert.deepEqual((await run(t, 'echo one >> "$SHEPHERD_PROGRESS"', null)).messages, []);
});

test('the script does not inherit the credentials of the action', async t => {
  Object.assign(process.env, {ACTIONS_RUNTIME_TOKEN: 'secret', KEPT: 'yes'});
  t.after(() => ['ACTIONS_RUNTIME_TOKEN', 'KEPT'].forEach(name => delete process.env[name]));
  assert.deepEqual((await run(t, '[ "$KEPT" = yes ] && ! env | grep secret')).messages, []);
});
