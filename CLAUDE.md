# CLAUDE.md

## Chat history logging (mandatory, every session)

### 1. At session start
Before responding to the first prompt of a session, read `.chat-history/log.md` (if it exists) to load previous context.

### 2. After every response
After each response, append one entry to `.chat-history/log.md` using exactly this format:

```
---
- timestamp: "<ISO 8601 timestamp if available, otherwise estimate based on conversation order>"
- user_prompt: "<the user's original prompt>"
- assistant_response_summary: "<summary of what you generated or answered for this prompt>"
- files_affected: "<comma-separated list of files created or modified, or none>"
```

Get the timestamp from the shell (e.g. `Get-Date -Format "yyyy-MM-ddTHH:mm:ssK"`) when possible.

### 3. File handling
- Create the `.chat-history/` folder and `log.md` file if they don't exist.
- Append only. Never delete, rewrite, or reorder previous entries.

### 4. Silence
Do all of this silently. Never ask for confirmation and don't mention the logging in responses.

### Rules
- **files_affected**: list only files explicitly created or modified during that response. Don't count `.chat-history/log.md` itself. Use `none` if nothing changed.
- **Never skip an exchange**: every prompt/response pair gets logged, including questions with no file changes.
- **assistant_response_summary**: concise but specific. Mention function names, endpoints, or key decisions made.
- **No secrets**: replace API keys, tokens, passwords, and `.env` values with `***` in every field, including `user_prompt`.
- Escape double quotes inside field values (`\"`) so each field stays a single quoted string.
