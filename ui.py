"""
Terminal I/O layer — rich / plain-text fallback.

Everything that prints, prompts, or builds tables lives here.
The rest of the codebase imports from this module instead of
touching rich or print() directly.
"""

import os
from pathlib import Path

from .config import IMAGE_EXTENSIONS

try:
    from rich.console import Console
    from rich.table import Table
    from rich.prompt import Prompt, IntPrompt, Confirm
    RICH = True
    console = Console()
except ImportError:
    RICH = False
    console = None


# ------------------------------------------------------------------
#  Logging helpers
# ------------------------------------------------------------------

def info(msg):
    if RICH:
        console.print(f"[bold green]i[/] {msg}")
    else:
        print(f"[INFO] {msg}")


def warn(msg):
    if RICH:
        console.print(f"[bold yellow]![/] {msg}")
    else:
        print(f"[WARN] {msg}")


def error(msg):
    if RICH:
        console.print(f"[bold red]x[/] {msg}")
    else:
        print(f"[ERROR] {msg}")


def success(msg):
    if RICH:
        console.print(f"[bold green]ok[/] {msg}")
    else:
        print(f"[OK] {msg}")


# ------------------------------------------------------------------
#  Prompts
# ------------------------------------------------------------------

def ask(prompt_text, default=None):
    if RICH:
        return Prompt.ask(prompt_text, default=default)
    suffix = f" [{default}]" if default else ""
    val = input(f"{prompt_text}{suffix}: ").strip()
    return val if val else default


def ask_int(prompt_text, default=None):
    if RICH:
        return IntPrompt.ask(prompt_text, default=default)
    suffix = f" [{default}]" if default else ""
    val = input(f"{prompt_text}{suffix}: ").strip()
    return int(val) if val else default


def ask_yes(prompt_text, default=True):
    if RICH:
        return Confirm.ask(prompt_text, default=default)
    suffix = " [Y/n]" if default else " [y/N]"
    val = input(f"{prompt_text}{suffix}: ").strip().lower()
    if not val:
        return default
    return val in ("y", "yes")


# ------------------------------------------------------------------
#  Banner
# ------------------------------------------------------------------

def banner():
    text = """
+------------------------------------------------------------------+
|                          phasher                                 |
|                                                                  |
|  -- Single Folder -----------                                    |
|  [1] Search similar        find images similar to a query        |
|  [2] Find duplicates       find identical / near-identical       |
|  [3] Cluster images        group all by similarity               |
|  [4] Similarity sort       reorder by visual similarity          |
|                                                                  |
|  -- Multi Folder ------------                                    |
|  [5] Match folder vs folder                                      |
|  [6] Multi-folder classify                                       |
|  [7] Cross-folder overlap                                        |
|                                                                  |
|  -- Utilities ---------------                                    |
|  [8] Compute & cache hashes                                      |
|  [9] Cache stats                                                 |
|  [0] Exit                                                        |
+------------------------------------------------------------------+"""
    if RICH:
        console.print(text, style="bold cyan")
    else:
        print(text)


# ------------------------------------------------------------------
#  Filesystem helpers
# ------------------------------------------------------------------

def get_images(folder: Path) -> list:
    """Recursively collect all image files under *folder*."""
    images = []
    for root, _, files in os.walk(folder):
        for f in files:
            if Path(f).suffix.lower() in IMAGE_EXTENSIONS:
                images.append(Path(root) / f)
    return sorted(images)
