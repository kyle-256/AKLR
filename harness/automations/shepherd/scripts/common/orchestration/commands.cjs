// `/shepherd pause|resume|cancel|retry <run_id>` on a thread. An accepted command carries a +1 reaction from
// github-actions[bot]; those reactions are the trusted history that tells a paused run from a cancelled one.
const COMMAND = /^\/shepherd (pause|resume|cancel|retry) ([1-9][0-9]{0,15})$/;

class RunCommands {
  constructor(repository) { this.repository = repository; }

  // The command as {action, runId}; null when the text is none.
  static parse(text) {
    const match = COMMAND.exec(text.trim());
    return match && {action: match[1], runId: match[2]};
  }

  async wasHandled(comment) {
    const reactions = await this.repository.ownReactions(comment.id);
    return reactions.includes('+1') || reactions.includes('-1');
  }

  async markHandled(comment, accepted) { await this.repository.react(comment.id, accepted ? '+1' : '-1'); }

  // What people's accepted commands, up to the comment `before`, last asked of a run: {paused, cancelled}.
  async stateOf(runId, issue, before = Infinity) {
    const accepted = [];
    const comments = (await this.repository.comments(issue)).filter(({id}) => id < before);
    for (const comment of comments.sort((a, b) => a.id - b.id)) {
      const command = RunCommands.parse(comment.body);
      if (command?.runId === String(runId) && await this.#isAccepted(comment)) accepted.push(command.action);
    }
    return {
      cancelled: accepted.includes('cancel'),
      paused: accepted.filter(action => action === 'pause' || action === 'resume').at(-1) === 'pause',
    };
  }

  async #isAccepted(comment) {
    return comment.user?.type === 'User' && comment.created_at === comment.updated_at &&
      (await this.repository.ownReactions(comment.id)).includes('+1');
  }
}

module.exports = {RunCommands};
