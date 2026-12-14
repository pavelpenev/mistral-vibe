# Building a TUI for the Felis Vibe fork over ACP

This guide targets the `felis-acp-extensions` fork at `cc81970c`, based on upstream Mistral Vibe
3.2.3 at `35af0100`. Its `vibe-acp` executable speaks Agent Client Protocol
(ACP) **v1** and pins Python SDK **1.0.0**. The published v1 specification has
features newer than that SDK. Use capabilities returned by the process you
started. [Felis fork capabilities](#felis-fork-capabilities) · [Vibe extensions](#vibe-extension-reference)
· [SDK pin](pyproject.toml#L31) · [ACP v1](https://agentclientprotocol.com/protocol/v1/initialization)

## Connect and run a turn

1. Launch `vibe-acp`, or `uv run vibe-acp` from this checkout. Start one reader for stdout, write one UTF-8 JSON-RPC object per line to stdin, and drain stderr separately. Install the dispatcher before `initialize`. Route responses by request ID, `session/update` by `params.sessionId`, and agent-initiated requests to their handlers. A permission request can arrive while your prompt is waiting. [Entrypoint](vibe/acp/entrypoint.py#L116) · [stdio smoke client](tests/acp/test_acp_entrypoint_smoke.py)
2. Send `initialize` with your highest supported protocol version, your actual `clientInfo`, and callbacks you implement. Close if the returned version is unsupported. The fork returns version 1 and uses the supplied identity in its app-server descriptor with `entrypoint="acp"`. [Initialization](vibe/acp/agent.py) · [published initialization](https://agentclientprotocol.com/protocol/v1/initialization)
3. When the provider has usable credentials, or requires none, send `session/new` with an **absolute** `cwd` and `mcpServers` (use `[]`). Keep `sessionId`, `modes`, `configOptions`, and `_meta.workspace_trust`. Buffer early notifications by session ID until its view exists. For `session/load`, start the view first because history arrives before the response. [Session creation/load](vibe/acp/agent.py)
4. Send `session/prompt` with content blocks. Keep reading through its final `stopReason` or error. To interrupt, send the `session/cancel` **notification**, answer every pending permission request for that turn with `{"outcome":{"outcome":"cancelled"}}`, mark unfinished tools cancelled locally, and accept in-flight updates until the prompt settles. If the prompt is waiting for an existing loop or automated turn, cancellation can interrupt that active turn and prevents a new prompt turn from starting. Once the prompt turn has finished and only feedback or response handling remains, cancellation stays attached to the foreground request and does not interrupt a promoted successor. A second real prompt is rejected, and three unexplained turn-start conflicts return `-31010`. The prompt may win the race or return `cancelled`. Vibe maps turn/output limits to `max_turn_requests` and `max_tokens`. Close with `session/close`. [Turn execution](vibe/acp/agent.py) · [cancellation](https://agentclientprotocol.com/protocol/v1/prompt-turn#cancellation)

These frames are illustrative wire examples from a generic client. The exact response varies with the client and provider. The `_meta` descriptors are the fork's discoverability surface, and fields not present in a real response are optional.

```jsonl
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":1,"clientInfo":{"name":"my-tui","version":"0.0.0"},"clientCapabilities":{}}}
{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1,"agentCapabilities":{"auth":{"logout":{}},"loadSession":true,"mcpCapabilities":{"http":true,"sse":false},"promptCapabilities":{"image":true,"audio":false,"embeddedContext":true},"sessionCapabilities":{"list":{},"fork":{},"close":{},"delete":{},"resume":{}},"_meta":{"context":{"version":1},"background":{"version":1},"queue":{"version":2,"methods":["read","prepare","enqueue","replace","remove","edit/start","edit/save","edit/cancel","edit/abandon","steer","resume"],"notifications":["updated"]},"subagents":{"version":1,"methods":["list","history"],"notifications":["updated"]}}},"authMethods":[{"id":"browser-auth","name":"Sign in through Mistral AI Studio","description":"Sign into Mistral Vibe through your Mistral AI Studio account."}],"agentInfo":{"name":"@mistralai/mistral-vibe","title":"Mistral Vibe","version":"3.2.3"}}}
```

A client can open a workspace with this request.

```jsonl
{"jsonrpc":"2.0","id":2,"method":"session/new","params":{"cwd":"/work/demo","mcpServers":[]}}
```

Suppose Vibe returned session ID `s-1`. These selected frames show a turn.

```jsonl
{"jsonrpc":"2.0","id":3,"method":"session/prompt","params":{"sessionId":"s-1","prompt":[{"type":"text","text":"Hello"}]}}
{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"s-1","update":{"sessionUpdate":"agent_message_chunk","messageId":"m-1","content":{"type":"text","text":"Hello!"}}}}
{"jsonrpc":"2.0","id":3,"result":{"stopReason":"end_turn","usage":{"inputTokens":3,"outputTokens":4,"totalTokens":7}}}
```

## Authenticate

Retain `result.authMethods`. A `-32000` session error can mean credentials are
needed. `_auth/status` reports provider usability and sign-out availability.
Browser availability depends on provider configuration. For a usable provider,
Vibe clears methods for client names beginning `JetBrains.`. [Auth selection](vibe/acp/agent.py) · [auth controller](vibe/acp/auth.py)

OIDC is selected through the existing `browser-auth` and
`browser-auth-delegated` method IDs; clients do not need a new method or a
backend-specific workflow. The delegated start response includes `attemptId`,
`expiresAt`, and `signInUrl`, plus `flow` when reported. The flow is normally
`browser` or `device`. Device flow can add `userCode`, `verificationUri`, and
`verificationUriComplete`. OIDC completion may omit `persistResult` because
its tokens are stored independently. Provider selection and console
pinning still apply: an administrator-pinned console wins, and a locked custom
domain must not be offered as a client-editable choice.

Vibe supports delegated OIDC sign-in for the first-party Mistral EU and US
regional API endpoints. When `_auth/status.signOutAvailable` is true, logout
clears first-party Mistral credentials and associated stored OIDC state for
providers using `MISTRAL_API_KEY`, including custom or regional Mistral
endpoints. Generic proxy and third-party providers keep existing Mistral OIDC
state when their credentials are signed out.

| Advertised method | Client action |
|---|---|
| `browser-auth` | Call `authenticate` with `methodId:"browser-auth"`. An already usable credential for the same tenant can return `{}`. |
| `browser-auth-delegated` | Opt in with `clientCapabilities._meta["browser-auth-delegated"] = true`. Start with `_meta:{"action":"start"}`, open `result._meta[methodId].signInUrl`, retain `attemptId`/`expiresAt`, then complete on the same process with `_meta:{"action":"complete","attemptId":"…"}`. |
| `vibe-setup` | Stock Vibe advertises this terminal method with `clientCapabilities._meta["terminal-auth"] = true`. When opted in, execute its private `_meta["terminal-auth"].command` with its `args`. |

Standard ACP terminal authentication is separate from Vibe's extension. Set
`clientCapabilities.auth.terminal:true`, use the client's configured Agent
command and base args, append descriptor `args`, apply `env`, and launch a
separate interactive process. The descriptor cannot provide the command and
the client MUST NOT call `authenticate`. Reconnect and initialize after exit
zero. [terminal authentication](https://agentclientprotocol.com/protocol/v1/authentication#terminal-authentication)

Browser `_meta` can select `signInTarget:"mistral"` or `"custom"`. Custom
requires `domain` and accepts `apiBaseUrl`. The configured provider is default
and an administrator-pinned console wins. Read `_auth/status`'s
`customDomainLocked` before offering a tenant picker. On a completed sign-in,
`result._meta[methodId].status` is `"completed"`. Delegated completion also
echoes `attemptId`. `persistResult:"completed"` confirms key persistence, while
`persistProviderResult`, `persistConsoleBaseUrlResult`, and
`persistVibeBaseUrlResult` are optional when applicable. [tenant selection](vibe/acp/auth.py) · [persistence](vibe/acp/auth.py)

## Session operations and compatibility with published v1

| Verb | Required wire fields | Optional fields | Return and compatibility |
|---|---|---|---|
| `initialize` | `protocolVersion` | `clientInfo`, `clientCapabilities` | Chosen `protocolVersion`, agent info/capabilities, `authMethods`. |
| `authenticate` | `methodId` | `_meta` | SDK-normalized auth result. Browser metadata remains in `result._meta`. Terminal auth does not use this verb. |
| `session/new` | `cwd`, `mcpServers` | `additionalDirectories` | `sessionId`, `modes`, `configOptions`, `_meta.workspace_trust`. |
| `session/load` | `cwd`, `sessionId`, `mcpServers` | `additionalDirectories` | Reuses an already-open in-process ACP session, including a running turn, then replays projected history and returns `modes`, `configOptions`, and `_meta.workspace_trust`. A session held by another Vibe process returns `-31011` with `data.session_id`. |
| `session/resume` | `sessionId`, `cwd`, `mcpServers` | `additionalDirectories` | Advertised through `sessionCapabilities.resume`. Returns `modes`, `configOptions`, and `_meta.workspace_trust`. Reuses an open handle, or opens the saved native session without replaying history. |
| `session/list` | none | optional absolute `cwd` filter and fork `cursor` | Result is `{sessions,nextCursor?}`. Rows have `sessionId`, `cwd`, optional `title` (default to preview), and ISO UTC `updatedAt`. Reuse the same `cwd`, use the returned cursor unchanged, and deduplicate `sessionId` if the catalog changes. Stop on absent `nextCursor` or a repeated token. If a cursor is rejected with `-32602` and `data.reason` `cursor_invalid` or `cursor_mismatch`, restart the listing without a cursor. The fork returns up to 50 non-archived rows. A legacy row may have `cwd:""`, which means unknown. Stock drains all native pages and returns one complete array. |
| `session/fork` | live source `sessionId`, `cwd`, `mcpServers` | `additionalDirectories`, `_meta.messageId` | Requires a live source and returns a new session handle with `modes` and `configOptions`. |
| `session/prompt` | `sessionId`, `prompt` | `_meta.user_display_content` | Foreground `stopReason`. Optional `usage` and `_meta.show_feedback_prompt`. |
| `session/cancel` | `sessionId` | none | Notification. Settle the pending prompt after cancellation. |
| `session/close` | `sessionId` | none | `{}` for a live session. A missing or already closed session retains `-32602` with `data.session_id`. Once the handler starts, setup and close await their shielded cleanup safely; closing during an active prompt interrupts it before returning. A prompt racing close may return `-32602`, or a prompt already completing may still return `end_turn` while feedback is dropped. |
| `session/delete` | `sessionId` | none | `{}`. Standard ACP deletion. Unknown sessions are an idempotent success. The fork also retains `_session/delete`. |
| `logout` | none | none | Standard ACP logout is always advertised by `agentCapabilities.auth.logout`. It returns `{}` when `_auth/status.signOutAvailable` is true. When it is false, both `logout` and `_auth/signOut` return `-32602`. |
| `session/set_config_option` | `sessionId`, `configId`, `value` | none | Updated `configOptions`. Current IDs are `mode`, `agent`, `model`, and `thinking`. Values are strings, including accepted integer-string `max_turns`/`max_tokens`. |
| `session/set_mode` | `sessionId`, `modeId` | none | Legacy setter. Invalid mode returns `{}` without changing state. Prefer returned `model`/`mode` config options. |

Use `session/resume` when the client has its own cached transcript and wants to reconnect without replaying history. Use `session/load` when the client needs Vibe to replay the transcript. Both requests require the normal session setup fields. On a warm request, Vibe reuses the open session with its existing launch settings. Vibe uses the request's `cwd` to compute `_meta.workspace_trust`. Send the session's current `cwd` so this metadata describes the attached workspace. On a cold request, Vibe opens the session with the supplied launch settings. `session/load` drains all history pages and replays the title, messages, reasoning, tools, and visible checkpoints in order before the response. Live updates and callbacks, including an in-flight turn, can interleave. Select the model through config rather than `session/set_model`. [setters](vibe/acp/agent.py) · [session setup](https://agentclientprotocol.com/protocol/v1/session-setup)

For cancellation, ACP also defines the generic JSON-RPC `$/cancel_request`
notification with `params:{"requestId":<request id>}`. It targets an
individual request; `session/cancel` is the ACP session-scoped prompt
cancellation notification. Vibe honors both. Setup and close finish safely if
cancellation arrives while initialization is in progress, and
`session/close` also safely interrupts an active prompt before returning. When
the SDK cancels a request handler, it returns error `-32800` (`Request
cancelled`). A running `session/prompt` can finish with
`stopReason:"cancelled"`, and shielded session operations can finish normally.
If the agent sends `$/cancel_request` for an outstanding agent-initiated
callback, clients should dismiss that callback by request ID and continue
servicing the session.

The returned `modes` object has `{currentModeId,availableModes:[{id,name,description?}]}`. Each `configOptions` row has `{id,name,category?,type:"select",currentValue,options:[{value,name,description?}]}`. Use the options Vibe sends. `mode` selects an approval policy, and `agent` appears when there is a choice of profiles. Model option values include `_meta.thinking_levels`, and the thinking selector uses category `thought_level`. Vibe also accepts integer strings for the unlisted `max_turns` and `max_tokens` settings. [Mode and agent options](vibe/acp/utils.py#L136)

MCP stdio entries require `{name,command,args:[strings],env:[{name,value}]}`. HTTP entries require `type:"http"`, `name`, `url`, and `headers:[{name,value}]`. Vibe 3.2.3 advertises HTTP with `mcpCapabilities.http:true` and does not advertise SSE. It accepts `additionalDirectories` even though it does not advertise that session capability. SSE and ACP-hosted transports are unsupported here and can return `-31002`. Newer boolean config options require `clientCapabilities.session.configOptions.boolean:{}`. `systemPrompt` is omitted. Standard session setup uses matching `cwd` and full `additionalDirectories`. See [published session setup](https://agentclientprotocol.com/protocol/v1/session-setup). [transport mapping](vibe/acp/agent.py)

Vibe delivers child-agent activity through the parent tool card and routes callbacks to the attached session. Clients of this fork can also open a read-only child transcript. [Child sessions](#child-sessions-in-the-felis-fork) · [Published ACP subagents](https://agentclientprotocol.com/protocol/v1/subagents)

## Prompts, rendering and callbacks

Route `session/update` by `params.sessionId` and keep handling agent requests while `session/prompt` is pending. The keys below are raw JSON keys. [ACP updates](https://agentclientprotocol.com/protocol/v1/prompt-turn) · [Projection](vibe/acp/session_updates.py#L186)

### Prompt content and messages

Vibe accepts `text`, `image`, embedded `resource`, and `resource_link` blocks. Text is joined with two newlines. Audio is unsupported. Images are base64 PNG, JPEG, GIF, or WebP, up to eight per message and 7.5 MiB of decoded bytes each so the encoded value stays within the provider's 10 MiB limit. `_meta.automatic:true` moves input behind ordinary blocks and excludes it from title input. [Content](vibe/acp/content.py#L41) · [Images](vibe/acp/image_blocks.py#L26)

| `sessionUpdate` | Client action |
|---|---|
| `user_message_chunk` | Append each tagged `content` block under `messageId`. Generic clients render their foreground submission locally. The exact `mistral-vibe-vscode` client receives a live foreground echo through ACP. Queue, steering, and replayed history still emit user chunks. |
| `agent_message_chunk` | Append under `messageId`, including a new ID for a local command reply. |
| `agent_thought_chunk` | Keep text under `messageId` in a separate reasoning stream. Completed hook output is emitted as thought text, both live and when the session is loaded. |
| `session_info_update` | Replace the title with `title` and retain ISO `updatedAt`. |
| `config_option_update` | Replace the complete `configOptions` model and use it for future selection controls. Idle config or model-catalog changes can send this update before the next prompt. |
| `usage_update` | Replace live context and cost counters. |

`content` is a union of `text`, `image`, `resource`, and `resource_link`. The wire shapes include `{"type":"text","text":"hello"}`, `{"type":"image","data":"…base64…","mimeType":"image/png"}`, `{"type":"resource","resource":{"uri":"file:///tmp/a.txt","mimeType":"text/plain","text":"hello"}}`, and `{"type":"resource_link","name":"a.txt","uri":"file:///tmp/a.txt","title":"A"}`. A resource has `uri`, optional `mimeType`, and either `text` or `blob`. A `resource_link` requires `name` and `uri` and accepts optional `title`, `description`, `mimeType`, and `size`. Guard images by the active model's image capability. [Message projection](vibe/acp/session_updates.py#L328) · [ACP content](https://agentclientprotocol.com/protocol/v1/schema#contentblock)

The first user chunk can carry opaque host presentation data. The request-side spelling is `session/prompt.params._meta.user_display_content` and the echoed spelling is the same nested object.

```jsonl
{"sessionUpdate":"user_message_chunk","messageId":"u-1","content":{"type":"text","text":"Run tests"},"_meta":{"user_display_content":{"version":"1","host":"vibe","content":[{"type":"text","text":"Run tests"}]}}}
```

Vibe requires nonblank string `version`, nonblank string `host`, and a `content` array of JSON objects. Preserve unknown content objects and render ordinary ACP blocks when the host is unknown. [Model](vibe/user_content.py#L125) · [Parser](vibe/acp/user_display_content.py#L8)

User metadata belongs on user chunks with valid metadata and does not change model input.

### Tool calls, checkpoints, and plans

Upsert `tool_call` and `tool_call_update` by `(sessionId,toolCallId)`. An update is partial, so retain omitted fields. The wire fields are `title`, `kind`, `status`, `content`, `locations`, `rawInput`, `rawOutput`, and optional `_meta`. `kind` is commonly `read`, `edit`, `search`, `execute`, `think`, `fetch`, or `other`. `status` is `pending`, `in_progress`, `completed`, or `failed`. [ACP tool calls](https://agentclientprotocol.com/protocol/v1/tool-calls) · [Projection](vibe/acp/session_updates.py#L378)

`content` can be `content` with a nested message block, `diff` with `path`, `oldText`, and `newText`, or `terminal` with `terminalId`. Keep unknown variants. `locations` normally use absolute `path` and optional `line`. Vibe adds `_meta.type:"file"`, `_meta.type:"file_range"` with `offset` and `limit`, or `_meta.type:"url"` with optional `title`, `char_count`, and `truncated`. [Locations](vibe/acp/session_updates.py#L552)

On Vibe effect cards, read the tool name from `_meta.tool_name` and the effect type from `_meta.effect_kind`. Other optional fields in `_meta` are `output_truncated`, `query`, `search_path`, `skill_name`, `agent`, `task`, `child_session_id`, `turn_count`, and `response`. Vibe maps cancelled or skipped effects to wire status `failed`. A replayed `tool_call` can already be completed or failed. [Effect metadata](vibe/acp/session_updates.py#L764) · [Status projection](vibe/acp/session_updates.py#L698)

Visible checkpoints are `tool_call` or `tool_call_update` with `kind:"think"` and `_meta.checkpoint_kind`. Their entry ID is `toolCallId`, details are `rawInput` on start and `rawOutput` on completion. `agent_change` checkpoints are journal-only. [Checkpoints](vibe/acp/session_updates.py#L813)

Plans are legacy here. Published plan updates are opt-in with `clientCapabilities.plan:{}`, but this fork still emits legacy `plan` only. Replace the complete `entries` list. Each entry has `content`, `priority` of `low`, `medium`, or `high`, and `status` of `pending`, `in_progress`, or `completed`. Cancelled items are omitted. `_meta.effect_entry_id` identifies its todo effect. [Plans](vibe/acp/session_updates.py#L788) · [ACP plans](https://agentclientprotocol.com/protocol/v1/agent-plan)

```jsonl
{"sessionUpdate":"plan","entries":[{"content":"Run tests","priority":"high","status":"in_progress"}],"_meta":{"effect_entry_id":"todo-4"}}
```

### Commands and config updates

`available_commands_update` replaces the complete palette. A command has `name`, `description`, and optional `input` serialized as `{ "hint": "…" }`, not a `root` wrapper. Built-ins and dispatcher arguments are `/help`, `/compact [instructions]`, `/reload`, `/log`, `/mcp status|login <alias>|logout <alias>`, `/proxy-setup [KEY value|KEY]`, `/retry [instructions]`, `/usage`, and `/data-retention`. The `/usage` description is a static advertised string, but its reply varies by account plan and active provider/model; render the advertised description rather than hard-coding a reply. Clients whose name starts with `t3-code` receive skills with a `$` prefix and can submit `$skill-name` to invoke one. User-invocable skills are otherwise added with their names and an `instructions for the skill` hint. Submit the selected command as one text block such as `/compact summarize failures`. [Registry](vibe/acp/commands/registry.py#L49) · [Serialization](vibe/acp/commands/controller.py#L176) · [Dispatch](vibe/acp/commands/controller.py#L121)

```jsonl
{"sessionUpdate":"available_commands_update","availableCommands":[{"name":"compact","description":"Compact conversation history by summarizing. Optionally pass instructions to guide the summary","input":{"hint":"Optional instructions to guide the compaction summary"}}]}
```

`/reload` republishes the palette. Do not assume every config change also produces `config_option_update`. When it does arrive, adopt the entire `configOptions` array. Vibe emits select options here. [Config options](https://agentclientprotocol.com/protocol/v1/session-config-options)

### Permissions

Vibe can request permission while a prompt is in flight. Display only the options supplied in the request: they are already filtered to the choices allowed for that tool and context. Return the selected `optionId`. The generic IDs are `allow_once`, `allow_always`, `allow_always_permanent`, and `reject_once`. With path grants, Vibe can offer `allow_session_exact`, `allow_session_directory_recursive`, `allow_permanent_exact`, and `allow_permanent_directory_recursive`. Several choices share `kind:"allow_always"`. The `toolCall` object may contain the rich tool title, kind, status, content, locations, raw input, and raw output; retain it when rendering permission context. Internal permission metadata such as `reads_only` and secret markers is not sent on the wire. [Permission builder](vibe/acp/utils.py#L59) · [ACP permissions](https://agentclientprotocol.com/protocol/v1/tool-calls#requesting-permission)

If metadata is present, `option._meta.required_permissions` contains entries such as `scope`, `invocation_pattern`, `session_pattern`, and `label`. Render it as detail and return the exact selected identifier.

```jsonl
{"jsonrpc":"2.0","id":20,"method":"session/request_permission","params":{"sessionId":"s-1","toolCall":{"toolCallId":"call-7"},"options":[{"optionId":"allow_once","name":"Allow once","kind":"allow_once"},{"optionId":"allow_always","name":"Allow for remainder of this session","kind":"allow_always"},{"optionId":"allow_always_permanent","name":"Always allow","kind":"allow_always"},{"optionId":"reject_once","name":"Deny","kind":"reject_once"}]}}
{"jsonrpc":"2.0","id":20,"result":{"outcome":{"outcome":"selected","optionId":"reject_once"}}}
```

The other outcome is `{"outcome":{"outcome":"cancelled"}}`. Selecting `reject_once` supplies Vibe's rejection feedback. On prompt cancellation, answer every pending permission with cancelled and accept late updates until the prompt settles. [Outcomes](https://agentclientprotocol.com/protocol/v1/tool-calls#requesting-permission)

### Questions and elicitation

When handling `elicitation/create`, Python clients MUST pass `use_unstable_protocol=True` to `connect_to_agent`. Advertise `clientCapabilities.elicitation.form:{}`. Vibe sends `elicitation/create` with `sessionId`, optional `toolCallId`, `message`, `mode:"form"`, and `requestedSchema`. It names fields `q0`, `q1`, and so on. Single select uses `oneOf`. Multi-select uses `items.anyOf`. Without form support Vibe disables its interactive question tool. [Builder](vibe/acp/agent.py) · [ACP elicitation](https://agentclientprotocol.com/protocol/v1/elicitation)

```jsonl
{"jsonrpc":"2.0","id":21,"method":"elicitation/create","params":{"sessionId":"s-1","toolCallId":"question-2","message":"User input required","mode":"form","requestedSchema":{"properties":{"q0":{"type":"string","title":"Speed","description":"Which speed?","oneOf":[{"const":"Fast","title":"Fast — Move quickly"},{"const":"Careful","title":"Careful — Check first"}]},"q1":{"type":"array","title":"Targets","description":"Which targets?","items":{"anyOf":[{"const":"A","title":"A"},{"const":"B","title":"B"}]}}},"required":["q0","q1"],"description":"Choose values"}}}
{"jsonrpc":"2.0","id":21,"result":{"action":"accept","content":{"q0":"Fast","q1":["A"]}}}
```

`requestedSchema.description` is the footer. Each question property uses `title` as its header and appends its context to the description. The illustrative `q0` and `q1` names are not a closed set, and omitted `requestedSchema.type` means `object`. Vibe 3.2.3 emits enum titles containing labels and the Felis fork continues to embed choice descriptions in `title` for compatibility with its existing client behavior. Recommended choices are displayed with a `(Recommended)` suffix. ACP SDK 1.0.0 also exposes an EnumOption `description` field, but do not assume clients receive descriptions separately from the title. Display `title`, submit its `const`, and preserve offered order. If titles collide, Vibe quotes every label in that question. A nonempty unknown string is accepted as free text with `is_other:true`. Unknown multi-select values are joined in supplied order with `, ` and set `is_other:true`. Malformed elicitation content is rejected with a callback result error; decline, cancel, or empty content denies it. [Choice conversion](vibe/acp/agent.py) · [Choice construction](vibe/acp/agent.py)

```jsonl
{"jsonrpc":"2.0","id":21,"result":{"action":"decline"}}
```

### Filesystem callbacks

Advertise each capability independently. `clientCapabilities.fs.readTextFile` enables `fs/read_text_file`. `writeTextFile` enables `fs/write_text_file`.

| Method | Request | Result |
|---|---|---|
| `fs/read_text_file` | `{ "sessionId":"s-1", "path":"/work/a.py", "line":12, "limit":40 }` | `{ "content":"…" }` |
| `fs/write_text_file` | `{ "sessionId":"s-1", "path":"/work/a.py", "content":"new text" }` | `{}` |

Both filesystem methods use an absolute `path`. On reads, `line` and `limit` are optional. `line` starts at 1, and `limit` is a line count. [ACP filesystem](https://agentclientprotocol.com/protocol/v1/file-system) · [File bridge](vibe/acp/tool_io.py#L35)

### Terminal callbacks

Advertise `clientCapabilities.terminal:true` only when the client owns processes. Implement all methods and retain the returned `terminalId`.

| Method | Request | Result |
|---|---|---|
| `terminal/create` | `sessionId`, `command`, optional `args`, `env:[{"name":"KEY","value":"v"}]`, `cwd`, `outputByteLimit` | `{ "terminalId":"term-1" }` |
| `terminal/output` | `sessionId`, `terminalId` | `{ "output":"…", "truncated":false }` |
| `terminal/wait_for_exit` | `sessionId`, `terminalId` | `{ "exitCode":0, "signal":null }` |
| `terminal/kill` | `sessionId`, `terminalId` | `{}` |
| `terminal/release` | `sessionId`, `terminalId` | `{}` |

Vibe does not send `toolCallId` with `terminal/create`. When the native tool has an ID, it emits a later `tool_call_update` containing a terminal reference. Vibe uses `wait_for_exit` for completion. `terminal/output` may include `exitStatus:{exitCode?,signal?}` in the result alongside `output` and `truncated`, but the bridge discards it. [ACP terminals](https://agentclientprotocol.com/protocol/v1/terminals) · [Bridge](vibe/acp/tool_io.py#L56)

### Usage and prompt result

`usage_update` reports live context consumption as `used` out of `size`. Optional `cost` has `amount` and `currency`. The update’s `_meta` has `steps`, `promptTokens`, `completionTokens`, `cachedTokens`, `totalTokens`, `tokensPerSecond`, `lastTurnDuration`, and `lastTurnTotalTokens`. An update can arrive after a prompt settles. During a prompt, Vibe sends a keepalive after 60 seconds without another update, so continue reading until the prompt settles.

A `session/prompt` result carries the foreground turn’s `stopReason`, including on `/retry`. Its optional `usage` reports the tokens consumed by that turn: `inputTokens`, `outputTokens`, `totalTokens`, and optional `cachedReadTokens`. The result can include `_meta.show_feedback_prompt:true`. Local command replies can omit usage. [Prompt and usage results](vibe/acp/agent.py) · [Usage notifications](vibe/acp/agent.py)

```jsonl
{"sessionUpdate":"usage_update","used":1200,"size":32768,"cost":{"amount":0.02,"currency":"USD"},"_meta":{"steps":4,"promptTokens":80,"completionTokens":120,"cachedTokens":20,"totalTokens":200,"tokensPerSecond":18.5,"lastTurnDuration":6.1,"lastTurnTotalTokens":200}}
```

## Felis fork capabilities

These are Felis-fork-only extensions and are not present in upstream Vibe 3.2.3 at `35af0100`. Check each `initialize.result.agentCapabilities._meta` descriptor before using it. Each family advertises its own version. An SDK extension helper adds the leading underscore, so `ext_method("queue/read", params)` is raw JSON-RPC `"_queue/read"`. Optional methods can return `-32601`. Malformed parameters return `-32602`.

| `_meta` descriptor | Advertised methods | Client opt-in |
|---|---|---|
| `context` | `{"version":1}` and `_context/read` | None |
| `background` | `{"version":1}` and `_background/list`, `_background/output`, `_background/stop` | None |
| `queue` | `{"version":2,"methods":["read","prepare","enqueue","replace","remove","edit/start","edit/save","edit/cancel","edit/abandon","steer","resume"],"notifications":["updated"]}` | `clientCapabilities._meta.queueUpdates:true` for `_queue/updated` |
| `subagents` | `{"version":1,"methods":["list","history"],"notifications":["updated"]}` | `clientCapabilities._meta.subagentUpdates:true` for `_subagents/updated`. See [Child sessions in the Felis fork](#child-sessions-in-the-felis-fork) |

### Queue

All requests carry `sessionId`. The native queue reports `maxItems` from `_queue/read`, defaulting to 32. `items` is an array of queued turns. `paused` is explicit, and `editing` is omitted while idle, otherwise `{"queueItemId":string}`. A queue item is `{"id":string,"createdAt":integer,"entries":[...]}`. Entries are non-empty and may be one user entry alone, context entries followed by one user entry, or context entries alone. They use `role` (`"context"` or `"user"`), optional `entryId`, non-empty `content`, and `annotations`. The only Vibe annotation is `vibe.userDisplayContent`. Canonical content is `text{text}`, `image{uri,mediaType?,altText?}`, `resource_link{uri,name?,title?,description?,mediaType?,size?}`, or `embedded_resource{uri,mediaType?,text OR blob}`. [Queue adapter](vibe/acp/_queue.py) · [Queue models](vibe/app_server/models.py#L1373)

| Request | Required parameters | Result |
|---|---|---|
| `_queue/read` | `sessionId` | `{"queue":... ,"activeTurnId":string or null,"eventId":integer}`. `activeTurnId` is nullable and set only for running or blocked turns. |
| `_queue/prepare` | `sessionId`, `prompt`. Optional `role`, `entryId`, `annotations` | `{"entry":<canonical entry>}`. Returns one entry and defaults `role` to `user`. |
| `_queue/enqueue` | `sessionId`, non-empty `entries`, stable non-empty `idempotencyKey` | `{"item":<queue item>}` |
| `_queue/replace` | Above plus `queueItemId` | `{"item":<queue item> or null}`. A missing item returns `item:null`. A missing native session returns `-32602` with the attached ACP handle in `data.session_id`. |
| `_queue/remove` | `sessionId`, `queueItemId` | The idempotent remove returns the current queue view, `{"queue":...,"activeTurnId":string or null,"eventId":integer}`, in the same shape as `_queue/read`. An absent item can already have started. |
| `_queue/edit/start` | `sessionId`, `queueItemId`, UUID `editId` | `{"queueItemId":string}` |
| `_queue/edit/save` | `sessionId`, `queueItemId`, UUID `editId`, non-empty `entries`, stable `idempotencyKey` | `{"item":<queue item>}` |
| `_queue/edit/cancel` / `_queue/edit/abandon` | `sessionId`, `queueItemId`, UUID `editId` | `{}` |
| `_queue/steer` | `sessionId`, `queueItemId`, `expectedTurnId` | `{"queueItemId":string,"turnId":string}` |
| `_queue/resume` | `sessionId` | Same shape as `_queue/read`. Resumes the paused queue first. |

`prepare` returns one canonical entry after prompt preparation and defaults its role to `user`. For writes, keep the exact canonical entries and the same idempotency key for retries. `edit/start` only reserves an edit UUID and returns the item ID. Save with that UUID. Cancel releases the hold and retains the queued item. Abandon releases the hold and retires the UUID even if edit or start is pending. Promotion may win before start or replace. Use one in-flight `_queue/read` and re-read after an update or reset. Reset discards pending responses. Reconcile ambiguous writes before retrying and do not blindly steer twice. Promoted turns report native `status` (`in_progress`, `completed`, `failed`, or `interrupted`) in queue notifications. Queue capability v2 runs the remove command and then returns the current queue view. An absent item can already have started. After a lost reply, refresh the queue before retrying. [Queue tests](tests/acp/test_agent_app_server.py#L394) · [Queue request handler](vibe/acp/_queue.py#L182)

With `queueUpdates:true`, `_queue/updated` sends one of these payloads: `{sessionId}`, `{sessionId,reset:true}`, `{sessionId,steered:{entryId,turnId}}`, or `{sessionId,queueItemId,turnId,status,entryId?}`. Match a steering `entryId` to the `user_message_chunk.messageId` even if confirmation arrives first. The server runs promoted turns automatically. Track them without sending a second `session/prompt`. `eventId` is the native read watermark and is not included in notifications. Take `expectedTurnId` from a fresh `activeTurnId`. On errors, native `-32602` `data.code` may be `not_found`, `conflict`, `not_steerable`, `stale_turn`, or `invalid_params`. A missing plain replace returns `{item:null}`. Reuse the exact canonical entry and idempotency key on retry, keep the original draft locally because workspace preparation may re-expand files. [Queue model](vibe/app_server/models.py#L1391) · [Queue forwarding](vibe/acp/agent.py)

After Vibe forwards the foreground turn's last events, a queued turn may start, stream, and request approval before the preceding `session/prompt` reply arrives. Keep servicing callbacks during this settlement window. `session/cancel` still belongs to the outstanding foreground request. To explicitly stop the promoted turn, wait for that reply, read `_queue/read`, and inspect its fresh `activeTurnId` before sending `session/cancel`. Cancellation is session-scoped and has no turn-ID parameter, so another promotion can race the request. If approval is not wanted, answer that permission request directly.

### Context

`_context/read` takes `{"sessionId":string}` and returns `{"breakdown":{...}}`. The breakdown has `contextWindow`, `compactionThreshold`, `usedTokens`, `measured`, `totalCharacters`, and `categories`. `usedTokens` is the API-measured prompt plus completion of the last model call. Counts are non-negative integers and `measured` is boolean. When `measured` is false, `usedTokens` is `0`. A captured model input can still supply category character counts while `estimatedTokens` is `0`. The runtime still supplies its context window, threshold, and character count. A reopened session can read a saved category split before another model call, although categories may remain empty when no saved payload is available. A category has string `id` (`system`, `tools`, `skills`, or `conversation`), integer `characters`, and integer `estimatedTokens`. If the attached backend does not implement the native read, Vibe returns `-32601`. Use `usage_update` as the fallback. [Breakdown builder](vibe/app_server/_context_breakdown.py#L327) · [Context models](vibe/app_server/protocol.py#L3399)

### Background processes

`_background/list` requires `{sessionId}` and returns `{"processes":[...]}`. Each process has `processId`, `command`, `status`, nullable `exitCode`, and string `createdAt`. Status is `running`, `completed`, `failed`, `stopped`, or `orphaned`. A stale attached native session returns `-32602` with `data.session_id`. Missing process errors from `_background/output` and `_background/stop` remain invalid-parameter errors. `_background/stop` takes `sessionId,processId` and returns `processId,status,exitCode`. A background `processId` is distinct from an ACP `terminalId`. [Background models](vibe/app_server/models.py#L1476)

`_background/output` requires `sessionId`, `processId`, `fromEnd`, `cursor`, `waitMs`, and `maxBytes`. There are no omitted defaults in this adapter. `cursor >= 0`, `0 <= waitMs <= 5000` ms, and `1 <= maxBytes <= 64000` bytes. Start with `fromEnd:true,cursor:0`. Continue with `fromEnd:false,cursor:nextCursor`. Available output is `{"availability":"available","processId":string,"outputBase64":string,"outputStartCursor":integer,"nextCursor":integer,"bytesAvailable":integer,"hasMore":boolean,"truncatedBefore":boolean,"isFinal":boolean}`. Unavailable output is `{"availability":"unavailable","processId":string}`. Preserve partial UTF-8 across chunks. If `truncatedBefore` or a cursor gap indicates lost output, surface the gap and do not pretend the text is complete. [Background output protocol](vibe/app_server/protocol.py#L1824) · [ACP handler](vibe/acp/agent.py)

### Child sessions in the Felis fork

This private Vibe convention requires the advertised `agentCapabilities._meta.subagents` object with `version:1` and methods containing `list` and `history`. Clients can ignore extra methods and notification names. Stock Vibe keeps the parent tool card and handles parent callbacks normally. [Advertised child-session capability](vibe/acp/agent.py) · [Child model](vibe/app_server/models.py#L1357) · [Rust list scenario](client-e2e/scenarios/conversation/subagent_view_open.py)

- Discovery and list. Call `_subagents/list` with the attached parent `sessionId`. The result has a `children` array of `PublicChildSession` summaries. The server binds the call to the parent attachment.
- Selected history request. Call `_subagents/history` with `sessionId`, `childSessionId`, optional opaque `before`, and optional integer `limit`. Without `before`, read the bounded latest tail, which defaults to 20 app-server history entries. For an older page, send the previous `nextCursor` unchanged as `before`. `nextCursor:null` ends paging. Items run oldest to newest. `limit` is 1 through 500 app-server history entries. An unknown `before` returns the native empty terminal page. The server verifies child membership before native history lookup.
- Selected history rendering. The result has `items` and `nextCursor`. Each item has `entryId` and `updates`, where every update is the inner ACP `params.update` object. The group contains the full contents of that entry as of the read and is routed to `childSessionId`. Entries can carry attachments, so page sizes vary in bytes. On each reread, replace the cached group keyed by `childSessionId` and `entryId`, including when `updates` is empty. If an entry grows from `go` to `going`, show `going` once. [Fork history handler](vibe/acp/_subagents.py#L58) · [Stock child fetch](vibe/cli-rust/src/subagents/fetch.rs#L40)
- Existing child refresh. Fetch the fresh latest page. If it shares no `entryId` with cached history, send `nextCursor` unchanged as before and prepend older pages until a shared ID is found or `nextCursor` is `null`. Keep the cached prefix before the first shared ID and replace the suffix with the fetched groups in chronological order, once per ID. If the beginning is reached with no overlap, use the fetched history as the replacement, including an empty result. An initial opening may show only the latest page. [Stock child fetch](vibe/cli-rust/src/subagents/fetch.rs#L40)
- Updates and reset. Only notifications require `clientCapabilities._meta.subagentUpdates:true`. `_subagents/updated` carries `{sessionId,child}` for a child change or `{sessionId,reset:true}` for a snapshot or handoff. On reset, discard pending list and history responses and fetch the child list again. Close the view if the selected child is absent from the new list. Allow one history read at a time and refetch if the child changes during a read. Refresh after callbacks settle. [Replay frames](vibe/acp/session_updates.py#L141) · [Subagent question scenario](client-e2e/scenarios/conversation/ask_user_question_subagents.py)

The summary returned by `_subagents/list` has `id`, `name`, `agentType`, optional `agentPath`, optional `model:{displayName,thinking}`, `status`, `tokenUsage:{inputTokens,outputTokens,totalTokens,cachedInputTokens}`, optional `contextUsage`, `createdAt`, and `updatedAt`. `status.type` is `idle`, `running`, `blocked`, `failed`, or `archived`. Running status includes `activeTurnId`. Blocked includes `activeTurnId`, `callbackId`, and `reason`. Failed includes `message`. [Child model](vibe/app_server/models.py#L1357) · [Child handler](vibe/acp/_subagents.py#L58)


## Vibe extension reference

This section documents the extensions implemented by the stock Vibe ACP agent. They are not portable ACP methods. In SDKs, `ext_method("review/state", params)` adds ACP's leading underscore. Raw JSON-RPC therefore uses `"_review/state"`. Vibe has no general extension catalogue. Unknown optional requests should be handled as `-32601` and unknown notifications may be ignored.

The tables use literal wire names. A question mark marks an optional field. Some Vibe metadata and trust fields deliberately use snake_case.

### Requests

| Client → agent request | Parameters | Result and effect |
|---|---|---|
| `_auth/status` | `{}` | `{authenticated,authState,signOutAvailable,customDomain,customDomainLocked,configError}`. `customDomain` and `configError` are always present and nullable. Without opt-in, `authState` is `signed_out`, `auth_not_required`, `os_keyring`, `vibe_home_env_file`, `process_env`, or `unsupported_provider`. Opt into the additional `cli_oidc` value with `clientCapabilities._meta["auth-status-cli-oidc"] = true`. When CLI OIDC is active, clients that omit the opt-in receive `os_keyring`. Sign-out is also available through standard `logout` when advertised. |
| `_auth/signOut` | `{}` | `{}`. Removes the active provider credential. Shares the sign-out behavior of standard `logout` and returns `-32602` when sign-out is unavailable. This stock extension is separate from ACP's advertised `agentCapabilities.auth.logout`. |
| `_config/schema` | `{}` | `{version,schema}` where `version` is a string and `schema` is a JSON Schema object. |
| `_session/set_title` | `{sessionId,title}` | `{}` and a `session_info_update`. Works for live and saved sessions. |
| `_session/delete` | `{sessionId}` | `{}`. Closes a live session and deletes its saved record when present. |
| `_loops/list` | `{sessionId}` | `{loops:[loop]}`. |
| `_loops/create` | `{sessionId,interval,prompt}` | `{loop}`. `interval` is a nonempty string such as `"5m"`. |
| `_loops/delete` | `{sessionId,loopId}` | `{loop}` containing the removed schedule. |
| `_loops/clear` | `{sessionId}` | `{count}`. |
| `_trust/status` | `{sessionId?,cwd?}` | `{trust_status,details}`. Omitting `sessionId` queries passive host state. An unknown supplied ID is an error. |
| `_trust/decision` | `{sessionId,decision,cwd?}` | `{trust_status,details}`. `decision` is `trust_repo`, `trust_cwd`, or `decline`. New/load also expose `_meta.workspace_trust.status`. |
| `_rewind/preview` | `{sessionId,messageId}` | `{paths:[string]}` for the selected entry. |
| `_rewind/to` | `{sessionId,messageId,restoreFiles?}` | `{messageContent,restoreErrors:[string],restoredPaths:[string]}`. `restoreFiles` defaults true and can modify working files. The client should trim its local transcript from the selected user entry and restore the returned draft. No history-reset notification is sent by stock ACP. |
| `_review/state` | `{sessionId}` | `{files:[reviewFile],scopes:[reviewScope]}`. |
| `_review/baseline` | `{sessionId,path}` | `{content}`. |
| `_review/turnDiff` | `{sessionId,path,owner}` | `{status,baseline,current}`. |
| `_review/hunks` | `{sessionId,path,owner?}` | `{hunks:[reviewHunk]}`. |
| `_review/approve` / `_review/revert` | `{sessionId,target}` | `{}`. Accepts or reverts the target's changes. |
| `_connectors/list` | `{sessionId}` | `{connectors:[connector],error}`. `error` is a bootstrap failure, not a per-connector error. |
| `_connectors/authUrl` | `{sessionId,name}` | `{url}`. `url` may be null when administrator setup is required. |
| `_connectors/connect` | `{sessionId,name}` | The recomputed connector-list object. |
| `_connectors/refresh` | `{sessionId,names:[string]}` | The recomputed connector-list object. `names` must be nonempty. Partial success remains a list. |
| `_connectors/toggle` | `{sessionId,name,disabled,toolName?}` | The recomputed connector-list object. `toolName` targets one tool. |
| `_identity/read` | `{sessionId}` | An identity object or `{}` when unavailable. |
| `_account/read` | `{sessionId}` | `{status,plan,planOffer,rateLimitAction,apiKey,budget}`. Nested optional values may be null. |
| `_logLevel/read` | `{}` | `{session,env,config,effective}`. |
| `_logLevel/write` | `{sessionId,sessionOverride?,configLevel?}` | The same object as read. Omitted fields retain values. Explicit null clears a setting. `sessionOverride` affects the process. `configLevel` persists and reloads runtime configuration. |
| `_voice/transcribeStart` | `{language?}` | `{ok,error?}`. Language defaults to `"en"`. |
| `_voice/transcribeStop` | `{}` | `{ok,text?,error?}`. Text defaults to `""` in the model. |
| `_voice/transcribeCancel` | `{}` | `{ok,error?}`. |
| `_voice/narrate` | `{userMessage?,assistantText?}` | `{ok,error?}`. Both strings default to empty. |
| `_voice/narrateCancel` | `{}` | `{ok,error?}`. |

### Exact nested shapes

`loop` is `{id,prompt,intervalSeconds,cron?,nextFireAt}`, where `cron` is optional only in the returned record, `nextFireAt` is Unix seconds, and `intervalSeconds` is nullable. Review owners are discriminated: `{kind:"agent",turnId}` or `{kind:"manual",index}`. Review targets are seven separate JSON lines, discriminated by `kind`:

```jsonl
{"kind":"region","path":"a.py","versionIndex":0,"ordinal":0}
{"kind":"regions","path":"a.py","regions":[{"versionIndex":0,"ordinal":0}]}
{"kind":"scope","owner":{"kind":"agent","turnId":3}}
{"kind":"scopeFile","owner":{"kind":"manual","index":0},"path":"a.py"}
{"kind":"file","path":"a.py"}
{"kind":"all"}
{"kind":"lastTurns","count":2}
```

`reviewFile` is `{path,status,regions}`. `status` is `modified`, `created`, `deleted`, or `binary_or_undecodable`. A text region is `{kind:"text",versionIndex,ordinal,owner,baselineStart,baselineLineCount,currentStart,currentLineCount,decision,dependsOn}`. An opaque region is `{kind:"opaque",versionIndex,ordinal,owner,reason,decision,dependsOn}`, where `reason` is `missing` or `binary_or_undecodable`. `decision` is `pending`, `keep`, or `revert`. `reviewScope` is `{owner,files:[{path,status,regionCount}]}`. A hunk is `{side,line,regions:[{versionIndex,ordinal}]}`, with `side` `additions` or `deletions`.

Account `status` is `ready`, `missing_key`, `unauthorized`, or `unavailable`. The nullable fields are `plan`, `planOffer`, `rateLimitAction`, `apiKey`, and `budget`. A plan has `{kind,name,title?}` with kind `api`, `chat`, or `mistral_code`. Both actions use `{kind,url}` with kind `switch_api_key` or `upgrade_to_pro`. `apiKey` has `{preview,scope,accessScope?}`. `budget` has `{usagePercentage,resetAt?,paygEnabled}`. [Account types](vibe/app_server/models.py#L88)

`_identity/read` returns `{}` when identity is unavailable. Otherwise it returns `{id,email,firstName,lastName,workspace,organization}`. Each field except `id` can be null. A non-null workspace or organization has `{id,name}`. [Identity types](vibe/app_server/models.py#L145)

A connector has `{name,enabled,reachability,tools,error}`. Both the row’s `error` and the list’s bootstrap `error` can be null. Reachability is `connected`, `needs_auth`, `needs_setup`, `needs_connect`, `unavailable`, or `unknown`. Tools have `{name,description,enabled}`. Set `clientCapabilities._meta["connectors-connect"]=true` to distinguish `needs_connect` from `needs_setup`. Disabled connectors report `unknown`. [Connector projection](vibe/acp/models.py#L33)

All five voice requests select the first live session, even when the caller supplies a different `sessionId`. With no live session they return `{"ok":false,"error":"No active session"}`. [Voice dispatch](vibe/acp/agent.py)

Trust responses retain the deliberate snake-case key `{trust_status,details}`. `trust_status` is `trusted`, `session`, or `untrusted`. `trust/decision` is anchored to the session `cwd`, and `details` may be null. When present, `details` is `{cwd,repoRoot?,detectedFiles,repoDetectedFiles,repoExplicitlyUntrusted,settingsPath,availableDecisions}`. `availableDecisions` contains `trust_repo`, `trust_cwd`, or `decline`. [Trust types](vibe/app_server/models.py#L203)

### Notifications

| Direction | Wire notification | Parameters |
|---|---|---|
| Client → agent | `_telemetry/send` | `{sessionId,event,properties?}`. `properties` defaults to `{}`. Only `vibe.at_mention_inserted` and `vibe.user_rating_feedback` are handled. Unknown events and sessions are ignored. |
| Agent → client | `_session/retrying` | `{sessionId,category,detail}`. |
| Agent → client | `_config/changed` | `{}`. Organization configuration changed. |
| Agent → client | `_voice/transcriptionDelta` | `{text?,error?}`. No session ID. |
| Agent → client | `_voice/narrationPrep` | `{}`. |
| Agent → client | `_voice/narrationDone` | `{}`. |
| Agent → client | `_voice/narrationError` | `{error}`. |

Voice notifications can interleave other requests and responses. Route them to the active voice interaction. Clients using an SDK that lacks extension helpers can send raw underscored JSON-RPC names directly.

### Errors and compatibility

The stock agent uses JSON-RPC/ACP errors `-32600` invalid request, `-32601` method not found or not implemented with optional `data.method`, `-32602` invalid parameters with missing-session `data.session_id`, and `-32603` internal error. A cancelled SDK request can return `-32800` (`Request cancelled`). Vibe application codes are `-32000` unauthenticated (including provider auth failures that can occur mid-prompt), `-31001` rate limited, `-31002` configuration error, `-31003` conversation limit, `-31004` context too long, `-31005` refusal, `-31006` compaction failure, `-31007` invalid image attachment, `-31008` images not supported, and `-31009` credential unavailable. Error objects are `{code,message,data?}`. SDK validation errors use `data:{errors:[...]}`. Preserve `data` rather than reducing an error to its message.

The common data forms are `-31001` `{provider?,model?,reason?,resetAt?}` and `-31004` `{provider,model}`, `-31005` `{provider,model,category?,explanation?}`, `-31006` `{reason}`, and `-31007` `{reason}`. A `-31001` with `reason:"usage_limit"` reports exhausted Vibe allowance and may include an ISO `resetAt`. `-31009` includes `data:{retryable:true}`; clients may retry after credentials become available. `-32000` from provider authorization has no provider data and can be returned while a prompt is running. Other Vibe errors may have no data. Queue delegated failures may retain the delegated code in `data.code`, as described in [Queue](#queue). Optional raw SDK `-32603` errors may carry `data.details` for unhandled exceptions.

Vibe also uses `-31010` when another ACP prompt is already running, `-31011` when a session is open in another process (with `data.session_id`), `-31012` when the active model requires a plan upgrade (with `data.reason:"model_requires_upgrade"` and optional `data.model`), `-31013` when the session connection has ended, and `-31014` when Windows denies access to Vibe's home directory. `-31013` has no required data. `-31014` has `{reason:"vibe_home_access_denied",path,vibeHome}`. App-server invalid user configuration errors are mapped to `-31002`.

For `context/read`, queue methods, `background/list`, and subagent reads, a stale attached native session uses `-32602` with `data.session_id` containing the external ACP session handle when that adapter can distinguish it. Missing processes in `background/output` and `background/stop` use ordinary `-32602` invalid parameters. A missing queue item returns `item:null` from `replace` or a fresh queue view from `remove`; other queue item failures expose only the client-facing `data.code`, such as `{code:"not_found"}`. The internal `queueItemId` marker is not sent to clients. An explicitly unsupported `_context/read` or background method uses `-32601`.

Telemetry is not a capability opt-in. `vibe.at_mention_inserted` forwards the supplied `properties`. `vibe.user_rating_feedback` defaults `rating` to `0`, adds the current model, and correlates the last request. Unknown event names and unknown sessions are ignored. [Telemetry handling](vibe/acp/agent.py)

Log levels are `DEBUG`, `INFO`, `WARNING`, `ERROR`, and `CRITICAL`. Effective precedence is session override, `DEBUG_MODE=true` first, then `LOG_LEVEL`, persisted config, and the default. Retry notifications use category `rate_limited`, `server_error`, `timed_out`, `connection`, or `unknown`, plus a string `detail`. [Log level chain](vibe/observability/logging.py#L133) · [DEBUG_MODE](vibe/observability/logging.py#L148) · [Retry notification](vibe/acp/agent.py)

Vibe supports the literal underscore-prefixed names in this guide. The ACP v1 specification prescribes reverse-DNS names for new private extensions. Handle `-32601` for optional requests, ignore unknown notifications, and accept additive response fields. [Vibe dispatcher](vibe/acp/agent.py) · [ACP extension rules](https://agentclientprotocol.com/protocol/v1/extensibility)
