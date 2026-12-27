# Troubleshooting

Collect enough detail to reproduce a problem while minimizing exposure of private data.

## Confirm the environment

    kriya version
    python --version
    kriya --help

Check that the intended Python environment and `kriya` executable are active. For user-scoped installs, confirm `~/.local/bin` is on `PATH`.

## Run diagnostics

    kriya doctor
    kriya doctor --json
    kriya status --json

Review workspace discovery, configuration parsing, filesystem access, disk space, Python compatibility, and required imports. Diagnostics are read-only and do not automatically repair a project.

## GUI or API errors

- Start the Control Center from the intended workspace with `kriya gui`.
- Use `kriya gui --no-open` to copy the local URL yourself.
- For daemon issues, run `kriya daemon --host 127.0.0.1 --port 0` and inspect its startup output.
- Record the sanitized request/correlation ID if one is shown.
- Do not expose the daemon beyond loopback unless you have deliberately evaluated the consequences.

## Create a support bundle

    kriya support-bundle --output ./kriya-support-bundle.zip

Open and inspect the ZIP before attaching it. Metadata minimization does not guarantee that every combination of environment details is anonymous.

## File a useful issue

Include KRIYA version, OS and Python version, installation method, exact command or GUI path, expected versus actual behavior, and a minimal safe reproducer. Never include credentials, API keys, passwords, private dataset rows, proprietary model weights, unredacted logs, or an unreviewed support ZIP.

[Open GitHub Issues](https://github.com/Irven-Systems/Kriya-AI/issues) · [Security page](https://github.com/Irven-Systems/Kriya-AI/security)
