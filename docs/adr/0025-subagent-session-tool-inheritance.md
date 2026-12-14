# 0025 Subagent Session Tool Inheritance

## Decision

A declared agent profile (a custom subagent's TOML, or a plugin/agent-path
agent) can inherit the root session's tool routes — MCP servers, connectors,
client-declared groups, and provided groups including `vibe.web_search` — via
the agent-file key `inherit_session_tools`. Inheritance is a ceiling the
profile narrows, never a grant, and root-only tools are never inherited.

- **Tier defaults.** A profile in the user tier (`~/.vibe/agents/`) inherits by
  default; profiles in the project (`.vibe/agents/`), plugin, and
  `agent_paths` tiers default to off. The tier is read from the configured
  search path the file was discovered under, not from its resolved location,
  so a symlinked `~/.vibe/agents` cannot reclassify user files as project. Any tier can override explicitly:
  `inherit_session_tools = true` opts in, `= false` opts out (including the
  user tier). The plugin-tier default-off is a captain-confirmed decision.
- **Root-only never inherited.** The `vibe.*` routes only the root session may
  call — goals, `move_to_project`, the `set_pr_auto_*` tools, and
  `ui.ask_user_question` — are denied to inheriting profiles both in the
  advertised tool list and at call time, whatever the profile declares.
- **Narrow-only over inherited routes.** Over inherited `group.tool` routes,
  the profile's `enabled_tools`/`disabled_tools` globs and
  `tools.<route>.permission` (restricted to `ask`/`never`) only narrow what
  the session holds; the runtime takes the stricter of the profile's ceiling
  and the parent's mode. A profile can never grant a route past the session's
  own permission.
- **Full-enumeration ceiling; post-bind absent = deny.** The provided-route
  ceiling enumerates every session route: one absent from the profile's globs,
  or root-only, is `deny`. An MCP server bound after the child was spawned is
  absent from its ceiling and therefore denied until the binding is rebuilt.
- **Call-time deny holds under bypass.** On the local harness, a declared
  inheriting child's provided-route ceiling is enforced at the call gate
  *before* the approval-mode shortcut, so a route the ceiling denies or omits
  is refused even when the session bypasses approvals (where `ask` would
  otherwise become `allow` and the permission resolver never runs). The
  MCP/connector snapshot pushed to the child's advertised capabilities is cut
  by the same ceiling (minus root-only) at compose time.
- **Ceiling keys use the Runtime's route names.** The route universe resolves
  MCP/connector group and tool names through the harness naming logic
  (`resolve_mcp_group_names`/`resolve_connector_group_names` and the per-tool
  resolvers), so a group whose normalized name collides is enumerated under
  its collision-digest-suffixed name — the name the child actually sees — and
  a ceiling key matches it.
- **Digest stability.** The authority/template digest folds the
  `inherit_session_tools` knob only when true and the ceiling only when
  non-empty, so a non-opted profile keeps byte-identical digests to before
  inheritance existed; a child spawned under an older authority keeps the
  template it was admitted with.
- **Plugin containment.** Declared children are spawned with `plugins = []`;
  the spawn path suppresses plugin restore for them, per the containment rule
  in [0007](0007-extension-mechanisms.md).

## Rationale

User-authored subagents under `~/.vibe/agents/` are the user's own
deliberate choice, so they should see the session's MCP and connector tools
without re-declaring them; project, plugin, and `agent_paths` profiles are
not, so they stay isolated unless they opt in explicitly. Inheritance as a
narrow-only ceiling keeps the parent's authority absolute, and keeping
non-opted digests byte-identical means existing saved children are not
invalidated by the feature. Cross-cutting extension mechanics follow
[0007](0007-extension-mechanisms.md), feature placement [0018](0018-modular-app-server-capabilities.md),
and the Session API path of [0020](0020-runtime-access-through-the-session-api.md).

## Agent Guidance

- Resolve `inherit_session_tools` per tier as above; validate it as a boolean
  when present and reject non-boolean values with the agent's config issue.
- Build the provided-route ceiling with `rust_agent_provided_tool_ceiling`:
  full enumeration, root-only and glob-absent routes deny, post-bind MCP
  servers deny until rebind.
- Fold the knob into the authority digest only when true, the ceiling only
  when non-empty.
- Spawn declared children with an empty plugin list and suppress plugin
  restore on the spawn path; never let a declared child restore plugins.

## Flag To User When

- A proposal would let a project/plugin/agent_paths profile inherit by
  default, or let any profile inherit a root-only route.
- A proposal would change the digest of a non-opted profile.
- A proposal would grant (rather than narrow) an inherited route via
  `enabled_tools`/`disabled_tools` or `tools.<route>.permission`.
