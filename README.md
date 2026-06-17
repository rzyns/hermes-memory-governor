# Memory Governor adapter configuration

`memory_governor` accepts an explicit adapter allowlist under `memory_governor.adapters`.
When the allowlist is omitted, the provider preserves the legacy in-process defaults:

```yaml
memory_governor:
  adapters:
    # Omitted `enabled` means: [builtin, local_fixture]
```

When `enabled` is present, it is fail-closed and exact: only the listed adapters are
initialized, in the same deterministic order as the list. Unknown adapter IDs raise a
configuration error during provider initialization.

```yaml
memory_governor:
  adapters:
    enabled:
      - honcho
      - holographic
    honcho:
      mode: read_only
      # Optional for local self-hosted Honcho; default is http://127.0.0.1:8001
      base_url: http://127.0.0.1:8001
      workspace: REVIEWED_HONCHO_WORKSPACE
      user_peer_id: REVIEWED_USER_PEER_ID
      assistant_peer_id: REVIEWED_ASSISTANT_PEER_ID
    holographic:
      # Optional. If omitted/null, resolves under the active Hermes profile home:
      # $HERMES_HOME/memory_governor/holographic/holographic.db
      # If set, the resolved path must still remain under $HERMES_HOME.
      db_path: null
      write_gate: allow_low_risk
  injection_mode: tool_only
  recall_token_budget: 400
```

## Adapter IDs

| Adapter | Locality | Write gate | Notes |
| --- | --- | --- | --- |
| `builtin` | in-process | adapter-defined | Legacy built-in memory facade. |
| `local_fixture` | local-only | adapter-defined | Test/development fixture adapter. |
| `honcho` | cloud/API | stage | Conservative v1: read-only HTTP search against an explicit Honcho identity tuple; readback/list/delete are unsupported/refused unless explicitly designed later. Requires an explicit `workspace`, `user_peer_id`, and `assistant_peer_id`; missing identity or failed health/peer-card probe makes the adapter unavailable rather than falling back to ambient defaults. |
| `holographic` | local-only | allow | Clean-room SQLite adapter under the run/profile home by default. Supports write/readback/search/list/delete for low-risk local classes. |

## Honcho safety contract

- Unit tests use injected fake clients and local fake HTTP servers.
- The default live client is standard-library HTTP only and defaults to local self-hosted Honcho at `http://127.0.0.1:8001`.
- Initialization performs read-only `GET /health` plus peer-card probes for the explicit `workspace`, `user_peer_id`, and `assistant_peer_id`.
- Search performs read-only peer-scoped message search for the explicit user and assistant peers.
- No Honcho workspace or peer is created by the adapter.
- Missing Honcho identity, failed health check, or failed peer-card probe makes the adapter unavailable.
- Writes/deletes are refused by default and must not commit through either fake or live clients.
- `honcho` v1 does not advertise local readback/list/delete support.

## Holographic safety contract

- Default database path is profile-local: `$HERMES_HOME/memory_governor/holographic/holographic.db`.
- A configured `db_path` must resolve under the active `$HERMES_HOME`; outside paths fail closed before directories or SQLite files are created.
- The v1 implementation is clean-room and standard-library SQLite only; see `LICENSE-REUSE-NOTE.md`.
- Search treats SQL `LIKE` wildcard characters as literal query text; wildcard enumeration is not a v1 feature.
- Local writes are verified through readback in provider smokes.
- Local deletion is verified by readback returning no entry.

## Raw listing policy

`mgov_list_entries` is more sensitive than search because it can enumerate bodies.
In v1, provider-level raw listing is allowed only for low-risk local stores
(`holographic` and `local_fixture`). High-authority built-in memory is explicitly
refused, and Honcho remains unsupported unless a separately reviewed list/readback
contract is designed.

## Example exact stacks

Honcho-only smoke:

```yaml
memory_governor:
  adapters:
    enabled: [honcho]
    honcho:
      mode: read_only
      base_url: http://127.0.0.1:8001
      workspace: REVIEWED_HONCHO_WORKSPACE
      user_peer_id: REVIEWED_USER_PEER_ID
      assistant_peer_id: REVIEWED_ASSISTANT_PEER_ID
```

Honcho + Holographic smoke:

```yaml
memory_governor:
  adapters:
    enabled: [honcho, holographic]
    honcho:
      mode: read_only
      base_url: http://127.0.0.1:8001
      workspace: REVIEWED_HONCHO_WORKSPACE
      user_peer_id: REVIEWED_USER_PEER_ID
      assistant_peer_id: REVIEWED_ASSISTANT_PEER_ID
    holographic: {}
```
