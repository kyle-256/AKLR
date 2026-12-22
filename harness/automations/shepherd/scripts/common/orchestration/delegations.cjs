// A delegation is one Worker run that serves a request. Its title says which one.

// How often Shepherd may continue one request before a person has to decide.
const MAX_CONTINUATIONS = 3;

// Every Worker workflow's run-name is "<name> #<issue, or 0> (<request>)".
const TITLE = /^[^#]+ #(0|[1-9][0-9]{0,9}) \(((?:comment|run)-[1-9][0-9]{0,18})\)$/;

class Delegation {
  constructor(scenario, run, issue, request) {
    this.scenario = scenario;
    this.run = run;
    // 0 when the request has no issue.
    this.issue = issue;
    this.request = request;
  }

  // The run as a delegation of this scenario; null when it is none.
  static from(scenario, run) {
    const title = scenario && TITLE.exec(run.display_title);
    return title ? new Delegation(scenario, run, Number(title[1]), title[2]) : null;
  }

  get id() { return this.run.id; }
  get url() { return this.run.html_url; }
  get finished() { return this.run.status === 'completed'; }

  // The attempt, as the title of the Shepherd run that was woken for it names it.
  get attemptId() { return `${this.run.id}-${this.run.run_attempt}`; }
}

class Delegations {
  constructor(repository, registry) {
    this.repository = repository;
    this.registry = registry;
  }

  of(run) { return Delegation.from(this.registry.ofRun(run), run); }

  // The Worker runs of every scenario. `filter` holds parameters of GitHub's list of workflow runs.
  async all(filter) {
    const delegations = [];
    for (const scenario of this.registry.all()) {
      const runs = await this.repository.dispatchedRuns(`${scenario.workflow}.yml`, filter);
      delegations.push(...runs.map(run => Delegation.from(scenario, run)).filter(Boolean));
    }
    return delegations;
  }

  // Those since a week ago, which is how far the dashboard and the scheduled wake look back.
  recent() { return this.all(Delegations.lastWeek()); }

  static lastWeek() { return {created: `>=${new Date(Date.now() - 7 * 86400000).toISOString()}`}; }

  // The delegations of one request, oldest first. Each one after the first continues the one before it.
  async ofRequest(request) {
    const delegations = [];
    for (const delegation of await this.all()) {
      if (delegation.request === request && !(await this.#refused(delegation))) delegations.push(delegation);
    }
    return delegations.sort((a, b) => a.id - b.id);
  }

  // Whether a target of the current attempt finished or stopped without its goal; the report's name says so.
  async missedGoal(delegation) {
    return (await this.#artifactNames(delegation)).includes(`report-${delegation.attemptId}-unmet`);
  }

  // A run that checkPlan refused saved no plan and took no resources, so it delegated nothing.
  async #refused(delegation) {
    return delegation.finished &&
      !(await this.#artifactNames(delegation)).some(name => name.startsWith(`plan-${delegation.id}-`));
  }

  async #artifactNames({run}) { return (await this.repository.artifacts(run)).map(({name}) => name); }
}

module.exports = {MAX_CONTINUATIONS, Delegation, Delegations};
