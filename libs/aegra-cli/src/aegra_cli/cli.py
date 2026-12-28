"""Aegra CLI - Command-line interface for managing self-hosted agent deployments."""

import importlib.util
import ipaddress
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from aegra_cli import __version__
from aegra_cli.commands import init
from aegra_cli.commands.db import db
from aegra_cli.env import load_env_file
from aegra_cli.templates import (
    fill_env_secrets,
    get_docker_compose,
    get_dockerfile,
    slugify,
)
from aegra_cli.utils.container_runtime import (
    ENV_CONTAINER_RUNTIME,
    ContainerRuntime,
    ProjectOwnership,
    RuntimeSelectionError,
    compose_argv,
    ensure_compose_plugin,
    ensure_postgres_running,
    ensure_runtime_ready,
    missing_binary_message,
    resolve_container_runtime,
    runtimes_owning_project,
)

console = Console()

# Default values for server options (single source of truth)
_DEFAULT_DEV_HOST = "127.0.0.1"
_DEFAULT_SERVE_HOST = "0.0.0.0"  # noqa: S104  # nosec B104 - intentional for Docker
_DEFAULT_PORT = 2026


def _windows_loop_args() -> list[str]:
    """Extra uvicorn args forcing a psycopg-compatible event loop on Windows.

    The default Proactor loop breaks the LangGraph psycopg pool (#513).
    Skipped when the installed aegra-api predates the factory module.
    """
    if sys.platform != "win32":
        return []
    if importlib.util.find_spec("aegra_api.utils.event_loop") is None:
        return []
    return ["--loop", "aegra_api.utils.event_loop:selector_loop_factory"]


def _resolve_server_option(
    ctx: click.Context,
    param_name: str,
    cli_value: str | int,
    *,
    env_var: str,
    default: str | int,
) -> str | int:
    """Resolve a server option with precedence: CLI flag > env var > default.

    Args:
        ctx: Click context to check parameter source.
        param_name: Name of the Click parameter.
        cli_value: Value from Click (may be the default).
        env_var: Environment variable name to check.
        default: The hardcoded default value.

    Returns:
        The resolved value with correct precedence.
    """
    source = ctx.get_parameter_source(param_name)
    if source == click.core.ParameterSource.COMMANDLINE:
        return cli_value
    env_val = os.environ.get(env_var)
    if env_val:
        try:
            return type(default)(env_val)
        except (ValueError, TypeError):
            msg = f"Invalid value for {env_var}: {env_val!r} (expected {type(default).__name__})"
            raise click.ClickException(msg) from None
    return default


# Attempt to get aegra-api version
try:
    from aegra_api import __version__ as api_version
except ImportError:
    api_version = "not installed"


@click.group()
@click.version_option(version=__version__, prog_name="aegra-cli")
def cli():
    """Aegra CLI - Manage your self-hosted agent deployments.

    Aegra is an open-source, self-hosted alternative to LangSmith Deployments.
    Use this CLI to run development servers, manage container services, and more.
    """
    pass


@cli.command()
def version():
    """Show version information for aegra-cli and aegra-api."""
    table = Table(title="Aegra Version Information", show_header=True, header_style="bold cyan")
    table.add_column("Component", style="bold")
    table.add_column("Version", style="green")

    table.add_row("aegra-cli", __version__)
    table.add_row("aegra-api", api_version)

    console.print()
    console.print(table)
    console.print()


def find_config_file() -> Path | None:
    """Find the manifest via AEGRA_CONFIG, else aegra.json/langgraph.json in cwd.

    Returns:
        Path to config file if found, None otherwise
    """
    # A pre-set AEGRA_CONFIG is a deliberate choice (docker-compose, systemd unit,
    # CI matrix). Discovery must not silently outrank it.
    #
    # Only honored when it resolves inside the current directory, so a stale
    # AEGRA_CONFIG exported in a shell cannot make `aegra dev` silently boot a
    # different project from the one you are standing in. Point elsewhere with -c.
    env_config = os.environ.get("AEGRA_CONFIG", "").strip()
    if env_config:
        resolved = Path(env_config).expanduser()
        if not resolved.is_absolute():
            resolved = Path.cwd() / resolved
        resolved = resolved.resolve()
        if resolved.is_relative_to(Path.cwd().resolve()) and resolved.is_file():
            return resolved

    # Check for aegra.json first
    aegra_config = Path.cwd() / "aegra.json"
    if aegra_config.exists():
        return aegra_config

    # Fallback to langgraph.json
    langgraph_config = Path.cwd() / "langgraph.json"
    if langgraph_config.exists():
        return langgraph_config

    return None


def find_serve_config_file() -> Path | None:
    """Like find_config_file, but AEGRA_CONFIG is used wherever it points and must exist.

    Raises:
        click.ClickException: AEGRA_CONFIG names a file that is missing.
    """
    env_config = os.environ.get("AEGRA_CONFIG", "").strip()
    if env_config:
        resolved = Path(env_config).expanduser().resolve()
        if resolved.is_file():
            return resolved
        # Serving a different config than the one named could drop its auth. The default
        # name stays optional so a langgraph.json project still starts.
        if env_config != "aegra.json":
            raise click.ClickException(f"AEGRA_CONFIG={env_config!r} not found")
    return find_config_file()


def get_project_slug(config_path: Path | None) -> str:
    """Get project slug from config file or directory name.

    Args:
        config_path: Path to aegra.json config file

    Returns:
        Slugified project name
    """
    if config_path and config_path.exists():
        try:
            with open(config_path, encoding="utf-8") as f:
                config = json.load(f)
                if "name" in config:
                    return slugify(config["name"])
        except (json.JSONDecodeError, OSError):
            pass

    # Fallback to directory name
    return slugify(Path.cwd().name)


def _is_loopback(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host.lower() == "localhost"


def _has_auth_path(config_path: Path) -> bool:
    """True when the config names an auth module. The server loads it even with AUTH_TYPE=noop."""
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        # The server reports a broken config itself.
        return False
    auth = config.get("auth") if isinstance(config, dict) else None
    return isinstance(auth, dict) and bool(auth.get("path"))


def ensure_docker_files(project_path: Path, slug: str) -> Path:
    """Ensure docker-compose.yml and Dockerfile exist.

    Args:
        project_path: Project directory path
        slug: Project slug for naming

    Returns:
        Path to docker-compose.yml
    """
    compose_path = project_path / "docker-compose.yml"
    if not compose_path.exists():
        console.print(f"[cyan]Creating[/cyan] {compose_path}")
        compose_path.write_text(get_docker_compose(slug), encoding="utf-8")

    dockerfile_path = project_path / "Dockerfile"
    if not dockerfile_path.exists():
        console.print(f"[cyan]Creating[/cyan] {dockerfile_path}")
        dockerfile_path.write_text(get_dockerfile(), encoding="utf-8")

    return compose_path


@cli.command()
@click.option(
    "--host",
    default=_DEFAULT_DEV_HOST,
    help="Host to bind the server to.",
    show_default=True,
)
@click.option(
    "--port",
    default=_DEFAULT_PORT,
    type=int,
    help="Port to bind the server to.",
    show_default=True,
)
@click.option(
    "--app",
    default="aegra_api.main:app",
    help="Application import path.",
    show_default=True,
)
@click.option(
    "--config",
    "-c",
    "config_file",
    default=None,
    type=click.Path(exists=True, path_type=Path),
    help="Path to aegra.json config file (auto-discovered if not specified).",
)
@click.option(
    "--env-file",
    "-e",
    "env_file",
    default=None,
    type=click.Path(exists=True, path_type=Path),
    help="Path to .env file (default: .env in project directory).",
)
@click.option(
    "--no-db-check",
    is_flag=True,
    default=False,
    help="Skip automatic PostgreSQL/Docker check.",
)
@click.option(
    "--file",
    "-f",
    "compose_file",
    default=None,
    type=click.Path(exists=True, path_type=Path),
    help="Path to docker-compose.yml file for PostgreSQL.",
)
@click.option(
    "--debug-port",
    default=None,
    type=int,
    help="Port for debugger to listen on (no debugger if not specified).",
    show_default=True,
)
@click.option(
    "--debug-host",
    default=None,
    help="Host for debugger to bind to (127.0.0.1 if not specified).",
    show_default=True,
)
@click.option(
    "--wait-for-client",
    is_flag=True,
    default=False,
    help="Break and wait for a debugger client to attach before starting.",
)
@click.option(
    "--no-reload",
    is_flag=True,
    default=None,
    help="Disable auto-reload",
)
@click.pass_context
def dev(
    ctx: click.Context,
    host: str,
    port: int,
    app: str,
    config_file: Path | None,
    env_file: Path | None,
    no_db_check: bool,
    compose_file: Path | None,
    debug_port: int | None,
    debug_host: str | None,
    wait_for_client: bool,
    no_reload: bool | None,
) -> None:
    """Run the development server with optional hot reload.

    Starts uvicorn with auto-reload enabled by default for development.
    The server will automatically restart when code changes are detected unless
    --no-reload is specified.

    Aegra auto-discovers aegra.json in the current directory, so you
    should run 'aegra dev' from your project root.

    By default, Aegra checks Docker or Podman and starts PostgreSQL if needed.
    With AEGRA_CONTAINER_RUNTIME unset, it uses a running Docker daemon, then
    installed Podman, then installed Docker. Set it to docker or podman to choose.
    Use --no-db-check to skip this behavior.

    Examples:

        aegra dev                        # Auto-discover config, start server

        aegra dev -c /path/to/aegra.json # Use specific config file

        aegra dev -e /path/to/.env       # Use specific .env file

        aegra dev --no-db-check          # Start without database check
    """
    # Validate debug options: --wait-for-client only makes sense with --debug-port
    if wait_for_client and debug_port is None:
        raise click.UsageError("--wait-for-client requires --debug-port to be set")
    if debug_host is not None and debug_port is None:
        raise click.UsageError("--debug-host requires --debug-port to be set")

    # Discover or validate config file
    if config_file is not None:
        # User specified a config file explicitly
        resolved_config = config_file.resolve()
    else:
        # Auto-discover config file in current directory
        resolved_config = find_config_file()

    if resolved_config is None:
        console.print(
            "[bold red]Error:[/bold red] Could not find aegra.json or langgraph.json.\n"
            "Run [cyan]aegra init[/cyan] to create a new project, or specify "
            "[cyan]--config[/cyan] to point to your config file."
        )
        sys.exit(1)

    console.print(f"[dim]Using config: {resolved_config}[/dim]")

    # Set AEGRA_CONFIG env var so aegra-api resolves paths relative to config location
    os.environ["AEGRA_CONFIG"] = str(resolved_config)

    # Load environment variables from .env file
    # Default: look in config file's directory first, then cwd
    if env_file is None:
        # Try config directory first
        config_dir_env = resolved_config.parent / ".env"
        if config_dir_env.exists():
            env_file = config_dir_env

    # Auto-copy .env.example to .env if .env doesn't exist
    if env_file is None:
        dot_env = resolved_config.parent / ".env"
        dot_env_example = resolved_config.parent / ".env.example"
        if not dot_env.exists() and dot_env_example.exists():
            example_text = dot_env_example.read_text(encoding="utf-8")
            dot_env.write_text(fill_env_secrets(example_text), encoding="utf-8")
            console.print(f"[cyan]Created[/cyan] {dot_env} [dim](copied from .env.example)[/dim]")

    loaded_env = load_env_file(env_file)
    if loaded_env:
        console.print(f"[dim]Loaded environment from: {loaded_env}[/dim]")
    elif env_file is not None:
        # User specified a file but it doesn't exist (shouldn't happen due to click validation)
        console.print(f"[yellow]Warning: .env file not found: {env_file}[/yellow]")

    # One local server: runs still marked executing at startup were left by the previous process.
    os.environ.setdefault("RECOVER_ORPHANED_RUNS_ON_STARTUP", "true")

    # Resolve host/port with precedence: CLI flag > env var > default
    host = _resolve_server_option(ctx, "host", host, env_var="HOST", default=_DEFAULT_DEV_HOST)
    port = _resolve_server_option(ctx, "port", port, env_var="PORT", default=_DEFAULT_PORT)

    # Check and start PostgreSQL unless disabled
    if not no_db_check:
        console.print()

        # Auto-generate docker-compose.yml if not specified and doesn't exist
        if compose_file is None:
            project_path = resolved_config.parent
            default_compose = project_path / "docker-compose.yml"
            if default_compose.exists():
                compose_file = default_compose
            else:
                slug = get_project_slug(resolved_config)
                compose_file = ensure_docker_files(project_path, slug)

        if not ensure_postgres_running(compose_file):
            console.print(
                "\n[bold red]Cannot start server without PostgreSQL.[/bold red]\n"
                "[dim]Use --no-db-check to skip this check.[/dim]"
            )
            sys.exit(1)
        console.print()

    # Build info panel content
    info_lines = [
        "[bold green]Starting Aegra development server[/bold green]\n",
        f"[cyan]Host:[/cyan] {host}",
        f"[cyan]Port:[/cyan] {port}",
        f"[cyan]App:[/cyan] {app}",
        f"[cyan]Config:[/cyan] {resolved_config}",
    ]
    if loaded_env:
        info_lines.append(f"[cyan]Env:[/cyan] {loaded_env}")
    if debug_port is not None:
        info_lines.append(f"[cyan]Debug port:[/cyan] {debug_port}")
        if debug_host is not None:
            info_lines.append(f"[cyan]Debug host:[/cyan] {debug_host}")
        if wait_for_client:
            info_lines.append("[cyan]Wait for client to attach:[/cyan] True")
    if no_reload:
        info_lines.append("\n[dim]Auto-reload is disabled[/dim]")
    info_lines.append("\n[dim]Press Ctrl+C to stop the server[/dim]")

    console.print(
        Panel(
            "\n".join(info_lines),
            title="[bold]Aegra Dev Server[/bold]",
            border_style="green",
        )
    )

    # .env files copied from older examples still carry HOST=0.0.0.0.
    if not _is_loopback(host) and not _has_auth_path(resolved_config):
        console.print(
            f"[yellow]Warning:[/yellow] No auth configured and the server listens on {host}, "
            "so any machine that can reach it can call the API.\n"
            "[dim]For local use, remove HOST from .env or pass --host 127.0.0.1.[/dim]"
        )

    # Build command. If debug_port is provided, wrap uvicorn with debugpy.
    cmd_uvicorn = ["-m", "uvicorn", app, "--host", host, "--port", str(port)]
    if not no_reload:
        cmd_uvicorn.append("--reload")
    cmd_uvicorn.extend(_windows_loop_args())

    if debug_port is not None:
        if importlib.util.find_spec("debugpy") is None:
            console.print(
                "[bold red]Error:[/bold red] debugpy is not installed.\n"
                "Install it with: [cyan]pip install 'aegra-cli[debug]'[/cyan]"
            )
            sys.exit(1)

        if not no_reload:
            console.print(
                "[yellow]Note:[/yellow] debugpy is active. Hot-reload will disconnect the debugger "
                "on each file change — reattach after every reload."
            )

        # Always bind debugpy to the debug host (default loopback) regardless of --host
        listen = str(debug_port)
        is_loopback = True

        # If debug_host is specified, warn if it's not loopback. Also handle ip v4 and v6 addresses
        if debug_host is not None:
            try:
                address = ipaddress.ip_address(debug_host)
                if address.version == 4:
                    listen = f"{debug_host}:{debug_port}"
                else:
                    listen = f"[{debug_host}]:{debug_port}"
                is_loopback = address.is_loopback
            except ValueError:
                if debug_host == "localhost":
                    listen = f"{debug_host}:{debug_port}"
                else:
                    console.print(
                        "[yellow]Warning:[/yellow] Invalid debug host specified. "
                        "Falling back to loopback binding for debugpy."
                    )

        if not is_loopback:
            console.print(
                Panel(
                    "[bold red]Warning:[/bold red] Debug host is non-loopback and exposes an "
                    "unauthenticated debug server!\n"
                    "[dim]Binding debugpy to a non-loopback address can allow remote code "
                    "execution. Use only if you understand the risk.[/dim]",
                    title="[bold red]Debug Exposure Warning[/bold red]",
                    border_style="red",
                )
            )
        cmd = [sys.executable, "-m", "debugpy", "--listen", listen]
        if wait_for_client:
            cmd.append("--wait-for-client")
        cmd.extend(cmd_uvicorn)
    else:
        cmd = [sys.executable] + cmd_uvicorn

    process = None
    try:
        # Use Popen for better signal handling across platforms
        process = subprocess.Popen(cmd)

        # Set up signal handler to forward signals to child process
        def signal_handler(signum, frame):
            if process and process.poll() is None:  # Process still running
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
            console.print("\n[yellow]Server stopped by user.[/yellow]")
            sys.exit(0)

        # Register signal handlers (SIGTERM not available on Windows)
        signal.signal(signal.SIGINT, signal_handler)
        if hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, signal_handler)

        # Wait for the process to complete
        returncode = process.wait()
        sys.exit(returncode)

    except FileNotFoundError:
        console.print(
            "[bold red]Error:[/bold red] uvicorn is not installed.\n"
            "Install it with: [cyan]pip install uvicorn[/cyan]"
        )
        sys.exit(1)
    except KeyboardInterrupt:
        # Fallback handler if signal handler didn't catch it
        if process and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
        console.print("\n[yellow]Server stopped by user.[/yellow]")
        sys.exit(0)


@cli.command()
@click.option(
    "--host",
    default=_DEFAULT_SERVE_HOST,
    help="Host to bind the server to.",
    show_default=True,
)
@click.option(
    "--port",
    default=_DEFAULT_PORT,
    type=int,
    help="Port to bind the server to.",
    show_default=True,
)
@click.option(
    "--app",
    default="aegra_api.main:app",
    help="Application import path.",
    show_default=True,
)
@click.option(
    "--config",
    "-c",
    "config_file",
    default=None,
    type=click.Path(exists=True, path_type=Path),
    help="Path to aegra.json config file (auto-discovered if not specified).",
)
@click.pass_context
def serve(ctx: click.Context, host: str, port: int, app: str, config_file: Path | None) -> None:
    """Run the production server.

    Starts uvicorn without --reload for production use.
    This command is typically used inside Docker containers.

    On Linux and macOS the command replaces itself with uvicorn, so the
    server is the container's PID 1: SIGTERM and SIGINT reach it directly,
    in-flight runs drain, and the exit code is uvicorn's own. Windows has
    no exec, so uvicorn runs there as a child process.

    Examples:

        aegra serve                         # Start production server

        aegra serve --host 0.0.0.0 --port 8080

    """
    # Discover or validate config file
    if config_file is not None:
        resolved_config = config_file.resolve()
    else:
        resolved_config = find_serve_config_file()

    if resolved_config is None:
        console.print(
            "[bold red]Error:[/bold red] Could not find aegra.json or langgraph.json.\n"
            "Run [cyan]aegra init[/cyan] to create a new project, or specify "
            "[cyan]--config[/cyan] to point to your config file."
        )
        sys.exit(1)

    # Set AEGRA_CONFIG env var
    os.environ["AEGRA_CONFIG"] = str(resolved_config)

    # Load .env file from config directory (same logic as dev command)
    config_dir_env = resolved_config.parent / ".env"
    loaded_env = load_env_file(config_dir_env if config_dir_env.exists() else None)

    # Resolve host/port with precedence: CLI flag > env var > default
    host = _resolve_server_option(ctx, "host", host, env_var="HOST", default=_DEFAULT_SERVE_HOST)
    port = _resolve_server_option(ctx, "port", port, env_var="PORT", default=_DEFAULT_PORT)

    info_lines = [
        "[bold green]Starting Aegra production server[/bold green]\n",
        f"[cyan]Host:[/cyan] {host}",
        f"[cyan]Port:[/cyan] {port}",
        f"[cyan]Config:[/cyan] {resolved_config}",
    ]
    if loaded_env:
        info_lines.append(f"[cyan]Env:[/cyan] {loaded_env}")

    console.print(
        Panel(
            "\n".join(info_lines),
            title="[bold]Aegra Server[/bold]",
            border_style="green",
        )
    )

    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        app,
        "--host",
        host,
        "--port",
        str(port),
        *_windows_loop_args(),
    ]

    try:
        if sys.platform == "win32":
            # os.exec* on Windows spawns a new process and ends this one at once,
            # so the server runs as a child there.
            result = subprocess.run(cmd, check=False)
            sys.exit(result.returncode)
        os.execvp(sys.executable, cmd)  # nosec B606 - the argv built above, no shell
    except FileNotFoundError:
        console.print(
            "[bold red]Error:[/bold red] uvicorn is not installed.\n"
            "Install it with: [cyan]pip install uvicorn[/cyan]"
        )
        sys.exit(1)
    except KeyboardInterrupt:
        console.print("\n[yellow]Server stopped.[/yellow]")
        sys.exit(0)


def _select_runtime() -> ContainerRuntime | None:
    """Pick a runtime and start it if needed. None means it is unusable, after printing why."""
    # up/down ignore .env unless we load it. Existing shell variables still win.
    load_env_file(None)
    try:
        runtime = resolve_container_runtime()
    except RuntimeSelectionError as exc:
        console.print(f"\n[bold red]{exc}[/bold red]")
        return None
    if not ensure_runtime_ready(runtime):
        return None
    if not ensure_compose_plugin(runtime):
        return None
    return runtime


def _down_targets(compose_file: Path) -> ProjectOwnership | None:
    """Runtimes for `down` to stop. None means nothing can be stopped, after printing why."""
    # An explicit runtime wins. Otherwise stop whichever runtime still has the project.
    load_env_file(None)
    if os.environ.get(ENV_CONTAINER_RUNTIME, "").strip():
        runtime = _select_runtime()
        if runtime is None:
            return None
        return ProjectOwnership([runtime], False)
    found = runtimes_owning_project(compose_file)
    if not found.runtimes:
        if found.listing_failed:
            console.print(
                "\n[bold red]Nothing was stopped: a runtime could not be checked.[/bold red]\n"
                f"Set {ENV_CONTAINER_RUNTIME} to docker or podman to choose one directly."
            )
            return None
        runtime = _select_runtime()
        if runtime is None:
            return None
        return ProjectOwnership([runtime], False)
    usable: list[ContainerRuntime] = []
    listing_failed = found.listing_failed
    for runtime in found.runtimes:
        if ensure_compose_plugin(runtime):
            usable.append(runtime)
        else:
            # Same outcome as a failed listing: stop the other owners, then exit non-zero.
            listing_failed = True
    if not usable:
        return None
    return ProjectOwnership(usable, listing_failed)


@cli.command()
@click.option(
    "--file",
    "-f",
    "compose_file",
    default=None,
    type=click.Path(path_type=Path),
    help="Path to docker-compose file.",
)
@click.option(
    "--build/--no-build",
    default=True,
    help="Build images before starting containers.",
)
@click.argument("services", nargs=-1)
def up(compose_file: Path | None, build: bool, services: tuple[str, ...]) -> None:
    """Start services with Docker Compose or Podman Compose.

    Uses docker-compose.yml which contains both postgres and the API service.
    Auto-generates Docker files if they don't exist.
    With AEGRA_CONTAINER_RUNTIME unset, it uses a running Docker daemon, then
    installed Podman, then installed Docker. Set it to docker or podman to choose.

    Examples:

        aegra up                    # Build and start all services

        aegra up --no-build         # Start without rebuilding

        aegra up postgres           # Start only postgres

        aegra up -f ./custom.yml    # Use custom compose file
    """
    # Determine which compose file to use
    project_path = Path.cwd()
    config_file = find_config_file()
    slug = get_project_slug(config_file)

    if compose_file is None:
        compose_file = ensure_docker_files(project_path, slug)
    elif not compose_file.exists():
        console.print(f"[bold red]Error:[/bold red] Compose file not found: {compose_file}")
        sys.exit(1)

    console.print(
        Panel(
            "[bold green]Starting Aegra services[/bold green]\n\n"
            f"[cyan]Compose file:[/cyan] {compose_file}",
            title="[bold]Aegra Up[/bold]",
            border_style="green",
        )
    )

    runtime = _select_runtime()
    if runtime is None:
        sys.exit(1)

    cmd = compose_argv(runtime, compose_file, "up", "-d")

    # Build unless --no-build is specified
    if build:
        cmd.append("--build")

    if services:
        cmd.extend(services)
        console.print(f"[cyan]Services:[/cyan] {', '.join(services)}")
    else:
        console.print("[cyan]Services:[/cyan] all")

    console.print(f"[dim]Running: {' '.join(cmd)}[/dim]\n")

    try:
        result = subprocess.run(cmd, check=False)
        if result.returncode == 0:
            console.print("\n[bold green]Services started successfully![/bold green]")
            console.print()
            logs_cmd = " ".join(compose_argv(runtime, compose_file, "logs", "-f"))
            console.print(f"[dim]View logs:    {logs_cmd}[/dim]")
            console.print("[dim]Stop:         aegra down[/dim]")
        else:
            console.print(
                f"\n[bold red]Error:[/bold red] {runtime.value} compose exited with code "
                f"{result.returncode}"
            )
        sys.exit(result.returncode)
    except FileNotFoundError:
        console.print(missing_binary_message(runtime))
        sys.exit(1)


@cli.command()
@click.option(
    "--file",
    "-f",
    "compose_file",
    default=None,
    type=click.Path(path_type=Path),
    help="Path to docker-compose file.",
)
@click.option(
    "--volumes",
    "-v",
    is_flag=True,
    default=False,
    help="Remove named volumes declared in the compose file.",
)
def down(compose_file: Path | None, volumes: bool) -> None:
    """Stop services with Docker Compose or Podman Compose.

    Runs compose down for the runtime that still has this project's containers.
    AEGRA_CONTAINER_RUNTIME selects docker or podman directly.

    Examples:

        aegra down                  # Stop services

        aegra down -v               # Stop and remove volumes

        aegra down -f ./custom.yml  # Stop specific compose file
    """
    console.print(
        Panel(
            "[bold yellow]Stopping Aegra services[/bold yellow]",
            title="[bold]Aegra Down[/bold]",
            border_style="yellow",
        )
    )

    if volumes:
        console.print("[yellow]Warning:[/yellow] Removing volumes - data will be lost!")

    project_path = Path.cwd()

    if compose_file:
        if not compose_file.exists():
            console.print(f"[bold red]Error:[/bold red] Compose file not found: {compose_file}")
            sys.exit(1)
        target_compose = compose_file
    else:
        target_compose = project_path / "docker-compose.yml"
        if not target_compose.exists():
            console.print("[yellow]No docker-compose.yml found. Nothing to stop.[/yellow]")
            sys.exit(0)

    console.print(f"\n[cyan]Stopping:[/cyan] {target_compose}")

    planned = _down_targets(target_compose)
    if planned is None:
        sys.exit(1)

    failed = False
    for runtime in planned.runtimes:
        cmd = compose_argv(runtime, target_compose, "down")
        if volumes:
            cmd.append("-v")
        console.print(f"[dim]Running: {' '.join(cmd)}[/dim]")
        try:
            result = subprocess.run(cmd, check=False)
        except FileNotFoundError:
            console.print(missing_binary_message(runtime))
            failed = True
            continue
        if result.returncode != 0:
            failed = True
    if failed:
        console.print("\n[bold red]Some services failed to stop.[/bold red]")
        sys.exit(1)
    if planned.listing_failed:
        console.print(
            "\n[yellow]Stopped the containers it could reach. "
            "Another runtime could not be checked or used.[/yellow]"
        )
        sys.exit(1)
    console.print("\n[bold green]Services stopped successfully![/bold green]")
    sys.exit(0)


# Register command groups and commands from the commands package
cli.add_command(init)
cli.add_command(db)


def main():
    """Entry point for the CLI."""
    cli()


if __name__ == "__main__":
    main()
