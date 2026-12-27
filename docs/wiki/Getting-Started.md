# Getting Started

This guide covers installing KRIYA v0.3.0-beta.6, validating a workspace, and opening the local Control Center.

## 1. Install

### Python / PyPI

    python -m pip install --upgrade --pre kriya-all
    kriya version

The distribution is named `kriya-all`; the installed command is `kriya`. A virtual environment is recommended.

### Debian / Ubuntu / Linux Mint (amd64)

    curl -fsSLo /tmp/kriya-archive-keyring.gpg https://irven-systems.github.io/Kriya-AI/apt/kriya-archive-keyring.gpg
    sudo install -Dm0644 /tmp/kriya-archive-keyring.gpg /usr/share/keyrings/kriya-archive-keyring.gpg
    echo 'deb [arch=amd64 signed-by=/usr/share/keyrings/kriya-archive-keyring.gpg] https://irven-systems.github.io/Kriya-AI/apt stable main' | sudo tee /etc/apt/sources.list.d/kriya.list
    sudo apt update
    sudo apt install kriya-ai

The APT package currently targets 64-bit Intel/AMD (`amd64`).

### macOS and Linux installer

    curl -fsSL https://raw.githubusercontent.com/Irven-Systems/Kriya-AI/main/installers/install.sh | bash
    kriya version

The user-scoped installer places `kriya` in `~/.local/bin`. Ensure that directory is on `PATH`.

### Windows PowerShell

    irm https://raw.githubusercontent.com/Irven-Systems/Kriya-AI/main/installers/install.ps1 | iex
    kriya version

Follow the installer output and reopen PowerShell if the `PATH` update is not visible.

> Check the [beta.6 release page](https://github.com/Irven-Systems/Kriya-AI/releases/tag/v0.3.0-beta.6) and [Actions workflow](https://github.com/Irven-Systems/Kriya-AI/actions/workflows/release-assets.yml) before relying on any specific platform binary.

## 2. Learn the command path

    kriya --help
    kriya guide
    kriya summary
    kriya status
    kriya doctor --json

These commands provide orientation and read-only status/diagnostic output.

## 3. Create a workspace

    kriya init my-ai
    cd my-ai
    kriya project validate
    kriya config validate
    kriya system info

Project configuration lives in `kriya.yaml`; the local model registry lives in `.kriya`.

## 4. Open the Control Center

    kriya gui

Use `kriya gui --no-open` to print the local URL without opening a browser automatically. The service is intended for local use and binds to loopback by default.

## 5. Go deeper

- [CLI Guide](CLI-Guide)
- [Control Center and Module Explorer](Control-Center-and-Module-Explorer)
- [Workspace Diagnostics and Support Bundles](Workspace-Diagnostics-and-Support-Bundles)
- [Troubleshooting](Troubleshooting)
