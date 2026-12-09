// Tool-timeout environment for spawned Claude agents.
//
// Claude Code's Bash tool defaults to a 2 min foreground timeout (10 min max).
// Generated-persistent benchmarks and formal sessions routinely need >= 4 min,
// so the default SIGTERMs the harness mid-measurement; the harness then reports
// `exited -15` as infrastructure_unhealthy, which triggers GPU failover and
// discards whole screening sets. The bound is enforced here rather than left to
// each agent remembering to background long commands.

export const DEFAULT_AGENT_BASH_TIMEOUT_MS = 30 * 60 * 1000;
const MIN_BASH_TIMEOUT_MS = 10 * 60 * 1000;
// The Bash tool must return before the agent itself is killed so the agent can
// still report a structured contract.
const AGENT_RESULT_MARGIN_MS = 2 * 60 * 1000;

function positiveInt(value) {
  const parsed = Number.parseInt(String(value ?? ''), 10);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : 0;
}

// A headless `claude --print` session kills its own background tasks when the
// turn ends, so a backgrounded GPU run (formal paired-ABBA, screening) dies
// mid-replay, leaves stale KFD queues, and the agent returns no contract.
// Force every long command into the foreground, bounded by the Bash timeout.
export const AGENT_DISALLOWED_TOOLS = Object.freeze(['Monitor', 'ScheduleWakeup']);

export function agentHeadlessEnv() {
  return { CLAUDE_CODE_DISABLE_BACKGROUND_TASKS: '1' };
}

// `formal`: director formal gates run one paired session in the foreground; a
// Bash call that omits `timeout` must not be killed at the shorter default.
export function agentBashTimeoutEnv(agentTimeoutMs, {
  env = {},
  config = {},
  formal = false,
} = {}) {
  const agentMs = positiveInt(agentTimeoutMs);
  const ceiling = agentMs
    ? Math.max(1000, agentMs - Math.min(AGENT_RESULT_MARGIN_MS, Math.floor(agentMs / 4)))
    : 0;
  const clamp = (value) => (ceiling ? Math.min(value, ceiling) : value);
  const maxMs = clamp(
    positiveInt(config.agent_bash_max_timeout_ms)
    || positiveInt(env.BASH_MAX_TIMEOUT_MS)
    || Math.max(MIN_BASH_TIMEOUT_MS, ceiling || DEFAULT_AGENT_BASH_TIMEOUT_MS));
  const defaultMs = formal ? maxMs : Math.min(maxMs, clamp(
    positiveInt(config.agent_bash_default_timeout_ms)
    || positiveInt(env.BASH_DEFAULT_TIMEOUT_MS)
    || DEFAULT_AGENT_BASH_TIMEOUT_MS));
  return {
    BASH_DEFAULT_TIMEOUT_MS: String(defaultMs),
    BASH_MAX_TIMEOUT_MS: String(maxMs),
  };
}
