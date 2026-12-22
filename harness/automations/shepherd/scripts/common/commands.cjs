// The control commands of a thread. An accepted command carries a +1 reaction from github-actions[bot]; those
// reactions are the trusted command history that tells a paused run from a cancelled one.
const BOT = 'github-actions[bot]';
const COMMAND = /^\/shepherd (pause|resume|cancel|retry) ([1-9][0-9]{0,15})$/;

const botMarks = async (commentId, {github, context}) => {
  const reactions = await github.paginate(github.rest.reactions.listForIssueComment,
    {...context.repo, comment_id: commentId, per_page: 100});
  return reactions.filter(r => r.user?.login === BOT && r.user?.type === 'Bot').map(r => r.content);
};

// What people's accepted commands, up to the comment `before`, last asked of a run.
const commandedState = async (runId, issue, tools, before = Infinity) => {
  const {github, context} = tools;
  const comments = await github.paginate(github.rest.issues.listComments,
    {...context.repo, issue_number: issue, per_page: 100});
  const accepted = [];
  for (const comment of comments.filter(c => c.id < before).sort((a, b) => a.id - b.id)) {
    const match = COMMAND.exec(comment.body.trim());
    if (match?.[2] === String(runId) && comment.user?.type === 'User' &&
        comment.created_at === comment.updated_at && (await botMarks(comment.id, tools)).includes('+1')) {
      accepted.push(match[1]);
    }
  }
  return {
    cancelled: accepted.includes('cancel'),
    paused: accepted.filter(action => action === 'pause' || action === 'resume').at(-1) === 'pause',
  };
};

module.exports = {COMMAND, botMarks, commandedState};
