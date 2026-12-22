// Everything the workflows ask of the orchestration code, one method for each job:
//
//   await new Shepherd({github, context, core}).wake();
//
// Each method hands over to one class, and this file is the only place that connects them.
const {Repository} = require('./repository.cjs');
const {ScenarioRegistry} = require('./scenarios.cjs');
const {Delegations} = require('./delegations.cjs');
const {RunCommands} = require('./commands.cjs');
const {RequestIntake} = require('./intake.cjs');
const {RequestGate} = require('./gate.cjs');
const {RunControl} = require('./control.cjs');
const {Waker} = require('./waker.cjs');
const {Dashboard} = require('./dashboard.cjs');
const {ProgressReader} = require('./progress.cjs');
const {ProgressPublisher} = require('./publisher.cjs');

class Shepherd {
  // `registry` defaults to scenarios.json.
  constructor({github, context, core}, registry = ScenarioRegistry.load()) {
    const repository = new Repository({github, context});
    const delegations = new Delegations(repository, registry);
    const commands = new RunCommands(repository);
    const waker = new Waker({repository, delegations, commands, core});
    this.context = context;
    this.core = core;
    this.repository = repository;
    this.intake = new RequestIntake({repository, registry, context});
    this.gate = new RequestGate({repository, registry, delegations, waker, context, core});
    this.control = new RunControl({repository, delegations, commands, context, core});
    this.waker = waker;
    this.dashboard = new Dashboard({repository, delegations, progress: new ProgressReader(repository), core});
  }

  // A command or label becomes a request: dispatches the Shepherd workflow.
  acceptRequest() { return this.intake.accept(); }

  // Before the model starts: refuses a repeated request or an outdated wake. `file` receives the earlier delegations.
  admitPlanning(options) { return this.gate.admitPlanning(options); }

  // Before a Worker takes resources: refuses a plan that is repeated, unauthorized or for a closed issue.
  checkPlan(plan) { return this.gate.checkPlan(plan); }

  // Runs a Worker's script and publishes its progress meanwhile.
  runScript(options) { return new ProgressPublisher(this).run(options); }

  // Keeps a run's report in one comment on its thread; a rerun updates it.
  recordConclusion({issue, report}) {
    return this.repository.keepComment(issue, `<!-- aklr-shepherd-result ${this.context.runId} -->`, report);
  }

  // Applies `/shepherd pause|resume|cancel|retry <run_id>`.
  controlRun() { return this.control.apply(); }

  // Wakes Shepherd for every ended Worker run that needs its decision.
  wake() { return this.waker.wake(); }

  // Redraws the dashboards until no Worker is active.
  followDashboard(options) { return this.dashboard.follow(options); }
}

module.exports = {Shepherd, ScenarioRegistry};
