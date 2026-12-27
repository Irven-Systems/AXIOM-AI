# KRIYA software updates

KRIYA uses the installation metadata recorded by its installers to choose the
correct updater. The Control Center **Software updates** page and the
`kriya update` CLI command call the same update service. A status check is
read-only; an update is installed only after an explicit confirmation.

## Check and install

```bash
kriya update --check
kriya update
kriya update --auto
kriya update --channel stable --check
kriya update --channel beta --check
```

`--check` reads the selected GitHub release metadata and never changes files.
Interactive `kriya update` asks before installing. `--auto` (also `--yes`
or `-y`) skips that prompt and is intended for explicit automation. The
default channel follows the install marker; an installation without channel
metadata falls back to beta. The Control Center checks the current installation
on the Updates page and offers an explicit Install action.

## Installation detection

Installers write a small, versioned `.kriya-install.json` marker beside the
managed application. It records the installer channel, exact release tag,
source reference, and beta/stable release channel. The updater also recognises
the prior versioned Linux release layout and the legacy KRIYA virtual
environment layout. Marker files must be regular files, must not be symlinks,
and are bounded before parsing. The API response omits local installation
paths.

| Installation | Update method |
| --- | --- |
| Linux x86_64 onedir bundle | Download and verify the release tarball, safely extract a new version directory, then atomically switch the `current` symlink |
| Linux single-file `.elf` install | Verify the standalone executable asset, put it in a versioned release directory, then atomically switch `current` |
| Linux AppImage | Detect the exact launched AppImage through the AppImage runtime, verify the matching asset and atomically replace only that image file |
| Debian/Ubuntu `.deb` | Package-manager managed; update with APT/dpkg or install the matching verified `.deb`. KRIYA will not overwrite dpkg-owned files |
| Windows standalone executable | Verify the release executable, stage a helper that waits until KRIYA processes exit, back up the old executable, swap the new one, verify its version and marker, and roll back on failure |
| Windows MSI | Windows Installer managed; update with the matching MSI. KRIYA will not overwrite MSI-owned files |
| macOS standalone CLI | Verify the release tarball and its embedded executable SHA-256 manifest, then atomically replace the managed `~/.local/bin/kriya` file with rollback |
| macOS/non-x86 Linux managed virtual environment | Upgrade the managed virtual environment from the exact published Git release tag |
| Ordinary Python package environment | Download the matching `kriya-all` wheel and verify the PyPI digest, wheel metadata, archive paths, and every RECORD entry before installation |
| Source checkout or custom `KRIYA_SOURCE_REF` | Manual Git update only; the updater will not replace local source files or silently switch branches |

Every downloaded release asset is checked against the release SHA-256 manifest before activation; a missing or mismatched digest aborts the update.

The platform update method is selected from the installation, not from the
operating system alone. For example, a Python virtual environment on Linux
does not get treated as a PyInstaller bundle.

## Installer channel selection

### Bash installer (Linux/macOS)

The default is beta (published prereleases are included). To select the latest
stable release:

```bash
curl -fsSL https://raw.githubusercontent.com/Irven-Systems/Kriya-AI/main/installers/install.sh | KRIYA_RELEASE_CHANNEL=stable bash
```

To pin an exact tag, set `KRIYA_RELEASE_TAG`. Its prerelease/stable status is
inferred from the tag; a conflicting explicit channel is rejected. On macOS
and non-x86 Linux, the installer defaults the source ref to that published
tag. Setting `KRIYA_SOURCE_REF` to a custom ref marks the installation as a
manual source checkout.

### Windows installer (PowerShell)

```powershell
irm https://raw.githubusercontent.com/Irven-Systems/Kriya-AI/main/installers/install.ps1 | iex
# Latest stable release:
.\install.ps1 -Channel stable
# Or pin a release; a prerelease tag infers beta and a final tag infers stable:
.\install.ps1 -Tag v0.3.0-beta.8
```

The default is beta. An explicit `-Channel stable` selects the latest
non-prerelease GitHub release. The installed executable is swapped only after
the staged binary passes its version check; the installer restores the prior
executable if the replacement fails.

## Data preservation and restart

The updater targets only the KRIYA application distribution and installer
metadata. It does not rewrite workspace directories, registered model files,
datasets, account data, MCP grants, or browser-local preferences. Linux
activates a new version by switching one symlink and keeps older release
directories available for manual rollback. Windows keeps the old executable
until the new one passes its version check; close all KRIYA processes when the
helper is waiting to swap the file. Updates require a restart to load the new
application code.

If an update cannot be completed (for example, no matching release asset or
PyPI package is published yet, a checksum fails, or the install layout cannot
be verified), the updater reports the failure and does not claim success.
Never bypass checksum verification or manually copy an unverified binary over
an existing installation.
