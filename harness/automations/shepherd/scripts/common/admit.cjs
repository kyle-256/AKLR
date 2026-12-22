const fs = require('node:fs');
const {MAX_CONTINUATIONS, delegationsOf} = require('./delegations.cjs');
const {noticeOf, listWakes, settledBecause} = require('./wake.cjs');

// Stops a repeated or outdated Shepherd run before the model starts, and saves what the program knows of the
// request's delegations to `file` for the model.
module.exports = async ({github, context, core}, {request, resumeRun, resumeAttempt, file}) => {
  const tools = {github, context};
  const delegations = await delegationsOf(request, tools);
  if (!resumeRun) {
    if (delegations.length) {
      core.setFailed(`Request ${request} was already delegated to ${delegations.at(-1).run.html_url}`);
    }
    return;
  }
  const notice = `${resumeRun}-${resumeAttempt}`;
  const delegation = delegations.find(({run}) => noticeOf(run) === notice);
  if (!delegation) return core.setFailed(`${notice} is not a current attempt of request ${request}`);
  const settled = await settledBecause(delegation, tools);
  if (settled) return core.setFailed(`Nothing to decide about run ${resumeRun}: ${settled}`);
  const earlier = (await listWakes(tools)).find(wake => wake.notice === notice && wake.run.id < context.runId);
  if (earlier) return core.setFailed(`Shepherd was already woken for ${notice} by ${earlier.run.html_url}`);
  fs.writeFileSync(file, JSON.stringify({
    continuations_left: Math.max(0, MAX_CONTINUATIONS + 1 - delegations.length),
    delegations: delegations.map(({scenario, run}) => ({
      scenario, run_id: String(run.id), attempt: run.run_attempt, conclusion: run.conclusion, url: run.html_url,
    })),
  }, null, 2));
};
