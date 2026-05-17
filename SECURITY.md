# Security Notes

Never commit real provider credentials.

Ignored local files include:

- `config_base/model_api_config.local.json`
- `.env` and `.env.*`
- `results/`
- `logs/`
- `tmp/`
- `.playwright-mcp/`
- `.mcp-node/node_modules/`

Before making the repository public, rotate any model, search, Firecrawl, or browser-service keys that were previously stored in local config files or pushed to a remote history.
