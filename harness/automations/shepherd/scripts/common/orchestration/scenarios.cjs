// The dynamic scenarios, each as {name, title, workflow}, where `workflow` names its Worker workflow.
class ScenarioRegistry {
  constructor(entries) {
    this.scenarios = Object.entries(entries).map(([name, {title, workflow}]) => ({name, title, workflow}));
  }

  static load() {
    return new ScenarioRegistry(require('../../../scenarios.json'));
  }

  all() { return this.scenarios; }

  named(name) { return this.scenarios.find(scenario => scenario.name === name); }

  // The scenario whose Worker workflow the run belongs to, if any.
  ofRun(run) {
    const file = run.path?.split('@')[0];
    return this.scenarios.find(({workflow}) => file === `.github/workflows/${workflow}.yml`);
  }
}

module.exports = {ScenarioRegistry};
