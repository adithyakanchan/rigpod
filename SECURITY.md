# Security Policy

## Reporting a vulnerability

Please report vulnerabilities privately through [GitHub's private reporting form](https://github.com/adithyakanchan/rigpod/security/advisories/new), not in a public issue or pull request.

Include the rigpod version, your Docker Engine version, what an attacker needs, what they gain, and steps to reproduce. Use dummy credentials, and remove real tokens, hostnames, and usernames from logs.

rigpod is maintained on a best-effort basis. You can expect a reply, a fix or an explanation, and credit in the release notes if you want it.

## Supported versions

Only the latest release receives security fixes.

## What rigpod protects, and what it doesn't

rigpod is built for one owner on their own machine. **Anyone who can use its socket effectively has root on the host**, because [access to Docker is equivalent to root](https://docs.docker.com/engine/install/linux-postinstall/). That includes every agent you connect over MCP.

| Trusted | Not trusted |
|---|---|
| The account running rigpod, and anyone who can log in as it | Other local users |
| MCP clients and agents you connect | Other machines on the network |
| Workload images you run, and whoever can write to your shared volumes | A serverless worker reaching another worker or its jobs |

These are vulnerabilities:

- Using the management API without access to the rigpod account.
- A serverless worker reading or completing another worker's jobs.
- Stored secrets, registry passwords, environment values, or Jupyter tokens appearing in a response, an error message, or the database in plain text.
- A pod making rigpod read, change, or delete host files outside its own workspace and volumes.
- One rigpod instance stopping or removing containers that belong to another.

These are known limits:

- Containers share the host kernel. Don't run hostile code in them.
- A workload can read and leak the secrets you attach to it.
- Job inputs, outputs, and stream chunks are stored unencrypted in the rigpod database.
- Someone with both the database and `.master.key` can decrypt everything. Keep backups of the two apart.
- MCP tool annotations such as "destructive" are hints. Use your client's approval prompts to control what an agent may do.

See the [security model](README.md#security-model) for how each part works.
