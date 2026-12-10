from __future__ import annotations

import getpass
import multiprocessing
import queue
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from multiprocessing.connection import Connection
from pathlib import Path

from .config import (
    ChatConfigStore,
    ChatModelConfig,
    EncryptedSQLiteSecretStore,
    InvalidMasterPasswordError,
    SecretStore,
)


@dataclass(frozen=True)
class ChatSetupResult:
    config: ChatModelConfig
    api_key: str


def unlock_chat_secrets(
    secrets: EncryptedSQLiteSecretStore,
    *,
    show_dialog: bool,
) -> bool:
    if secrets.unlocked:
        return True
    if not show_dialog:
        return False
    try:
        return _show_master_password_dialog(secrets)
    except ChatSetupUIUnavailableError:
        return _prompt_master_password(secrets)


class ChatSetupUIUnavailableError(RuntimeError):
    pass


class ChatSetupCancelledError(RuntimeError):
    pass


def ensure_chat_setup(
    configs: ChatConfigStore,
    secrets: SecretStore,
    *,
    show_dialog: bool,
    force_dialog: bool = False,
) -> ChatSetupResult | None:
    prompt = _setup_dialog_or_terminal if show_dialog else None
    return _ensure_chat_setup(configs, secrets, prompt, force_dialog)


def _ensure_chat_setup(
    configs: ChatConfigStore,
    secrets: SecretStore,
    prompt: Callable[[ChatModelConfig | None], tuple[ChatModelConfig, str] | None] | None,
    force_dialog: bool = False,
) -> ChatSetupResult | None:
    active = configs.active()
    if active is not None and not force_dialog:
        key = secrets.get(active.id)
        if key:
            return ChatSetupResult(active, key)
    if prompt is None:
        return None
    entered = prompt(active)
    if entered is None:
        return None
    config, key = entered
    secrets.set(config.id, key)
    configs.save(config)
    return ChatSetupResult(config, key)


def prepare_session_chat(configs: ChatConfigStore) -> ChatSetupResult:
    """Unlock the chat model before the live session opens its camera window."""
    if sys.platform == "darwin":
        try:
            return _run_session_dialog(configs.database)
        except ChatSetupUIUnavailableError:
            return _prepare_session_chat(configs, _prompt_master_password, _prompt_setup)
    return _prepare_session_chat(configs, _unlock_with_dialog, _setup_dialog_or_terminal)


def _unlock_with_dialog(secrets: EncryptedSQLiteSecretStore) -> bool:
    return unlock_chat_secrets(secrets, show_dialog=True)


def _setup_dialog_or_terminal(
    active: ChatModelConfig | None,
) -> tuple[ChatModelConfig, str] | None:
    try:
        return _show_setup_dialog(active)
    except ChatSetupUIUnavailableError:
        return _prompt_setup(active)


def _prepare_session_chat(
    configs: ChatConfigStore,
    unlock: Callable[[EncryptedSQLiteSecretStore], bool],
    prompt: Callable[[ChatModelConfig | None], tuple[ChatModelConfig, str] | None],
) -> ChatSetupResult:
    secrets = EncryptedSQLiteSecretStore(configs.database)
    try:
        if not unlock(secrets):
            raise ChatSetupCancelledError("chat secrets remain locked")
        configured = _ensure_chat_setup(configs, secrets, prompt)
    finally:
        secrets.lock()
    if configured is None:
        raise ChatSetupCancelledError("a chat model is required to start Kinveil")
    return configured


def _run_session_dialog(database: Path) -> ChatSetupResult:
    # Tk keeps process-wide Apple event handlers after its root is destroyed.
    # A spawned interpreter keeps those handlers out of OpenCV's Cocoa loop.
    context = multiprocessing.get_context("spawn")
    receive, send = context.Pipe(duplex=False)
    process = context.Process(target=_session_dialog_worker, args=(database, send))
    with receive, send:
        process.start()
        send.close()
        try:
            result = receive.recv()
        except EOFError as exc:
            raise ChatSetupUIUnavailableError("Kinveil's graphical setup exited early") from exc
        except KeyboardInterrupt:
            if process.is_alive():
                process.terminate()
            raise
        finally:
            process.join()
            process.close()
    if isinstance(result, (ChatSetupUIUnavailableError, ChatSetupCancelledError)):
        raise result
    return result


def _session_dialog_worker(database: Path, send: Connection) -> None:
    # The unlocked API key only crosses a private pipe, never argv or stdout.
    with send:
        try:
            result = _prepare_session_chat(
                ChatConfigStore(database), _show_master_password_dialog, _show_setup_dialog
            )
        except (ChatSetupUIUnavailableError, ChatSetupCancelledError) as exc:
            send.send(exc)
        else:
            send.send(result)


def _show_setup_dialog(
    existing: ChatModelConfig | None,
) -> tuple[ChatModelConfig, str] | None:
    try:
        import tkinter as tk
        from tkinter import messagebox
    except ImportError as exc:
        raise ChatSetupUIUnavailableError("Python Tk support is unavailable") from exc

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise ChatSetupUIUnavailableError("a graphical display is unavailable") from exc
    root.title("Kinveil Chat Model")
    root.resizable(False, False)
    root.attributes("-topmost", True)
    values = {
        "name": tk.StringVar(value=existing.name if existing else "My chat model"),
        "url": tk.StringVar(value=existing.base_url if existing else "https://api.deepseek.com"),
        "model": tk.StringVar(value=existing.model if existing else "deepseek-chat"),
        "key": tk.StringVar(),
    }
    fields = (
        ("Display name", "name", False),
        ("API base URL", "url", False),
        ("Model", "model", False),
        ("API key", "key", True),
    )
    for row, (label, key, secret) in enumerate(fields):
        tk.Label(root, text=label, anchor="w", width=14).grid(
            row=row, column=0, padx=(16, 8), pady=7, sticky="w"
        )
        tk.Entry(root, textvariable=values[key], width=48, show="•" if secret else "").grid(
            row=row, column=1, padx=(0, 16), pady=7
        )
    result: list[tuple[ChatModelConfig, str]] = []

    def save() -> None:
        try:
            config = ChatModelConfig(
                id=existing.id if existing else "default",
                name=values["name"].get().strip(),
                base_url=values["url"].get().strip(),
                model=values["model"].get().strip(),
            )
            api_key = values["key"].get().strip()
            if not api_key:
                raise ValueError("API key cannot be empty")
        except ValueError as exc:
            messagebox.showerror("Invalid settings", str(exc), parent=root)
            return
        result.append((config, api_key))
        root.destroy()

    buttons = tk.Frame(root)
    buttons.grid(row=len(fields), column=0, columnspan=2, pady=(8, 16))
    tk.Button(buttons, text="Cancel", command=root.destroy, width=10).pack(side="left", padx=6)
    tk.Button(buttons, text="Save", command=save, width=10, default="active").pack(
        side="left", padx=6
    )
    root.bind("<Return>", lambda _event: save())
    root.protocol("WM_DELETE_WINDOW", root.destroy)
    root.eval("tk::PlaceWindow . center")
    root.mainloop()
    return result[0] if result else None


def _prompt_setup(
    existing: ChatModelConfig | None,
) -> tuple[ChatModelConfig, str] | None:
    defaults = existing or ChatModelConfig(
        id="default",
        name="My chat model",
        base_url="https://api.deepseek.com",
        model="deepseek-chat",
    )

    def ask(label: str, default: str) -> str:
        entered = input(f"{label} [{default}]: ").strip()
        return entered or default

    try:
        config = ChatModelConfig(
            id=defaults.id,
            name=ask("Display name", defaults.name),
            base_url=ask("API base URL", defaults.base_url),
            model=ask("Model", defaults.model),
        )
        api_key = getpass.getpass("API key: ").strip()
    except (EOFError, KeyboardInterrupt):
        return None
    if not api_key:
        return None
    return config, api_key


def _show_master_password_dialog(secrets: EncryptedSQLiteSecretStore) -> bool:
    try:
        import tkinter as tk
        from tkinter import messagebox
    except ImportError as exc:
        raise ChatSetupUIUnavailableError("Python Tk support is unavailable") from exc

    creating = not secrets.initialized
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise ChatSetupUIUnavailableError("a graphical display is unavailable") from exc
    root.title("Create Kinveil Master Password" if creating else "Unlock Kinveil")
    root.resizable(False, False)
    root.attributes("-topmost", True)
    password = tk.StringVar()
    confirmation = tk.StringVar()
    status = tk.StringVar()
    description = (
        "Create a master password to encrypt the local API key.\n"
        "This password is not stored and cannot be recovered."
        if creating
        else "Enter the master password to decrypt the local API key in memory."
    )
    tk.Label(root, text=description, justify="left").grid(
        row=0, column=0, columnspan=2, padx=18, pady=(16, 10), sticky="w"
    )
    tk.Label(root, text="Master password", width=16, anchor="w").grid(
        row=1, column=0, padx=(18, 8), pady=7, sticky="w"
    )
    password_entry = tk.Entry(root, textvariable=password, width=38, show="•")
    password_entry.grid(row=1, column=1, padx=(0, 18), pady=7)
    entries = [password_entry]
    next_row = 2
    if creating:
        tk.Label(root, text="Confirm password", width=16, anchor="w").grid(
            row=2, column=0, padx=(18, 8), pady=7, sticky="w"
        )
        confirmation_entry = tk.Entry(
            root, textvariable=confirmation, width=38, show="•"
        )
        confirmation_entry.grid(row=2, column=1, padx=(0, 18), pady=7)
        entries.append(confirmation_entry)
        next_row = 3
    unlocked: list[bool] = []
    results: queue.Queue[Exception | None] = queue.Queue()
    unlocking = False

    tk.Label(root, textvariable=status, anchor="w").grid(
        row=next_row, column=0, columnspan=2, padx=18, sticky="w"
    )

    def close() -> None:
        if not unlocking:
            root.destroy()

    def finish_unlock() -> None:
        nonlocal unlocking
        try:
            error = results.get_nowait()
        except queue.Empty:
            root.after(40, finish_unlock)
            return
        if error is None:
            unlocked.append(True)
            root.withdraw()
            root.update_idletasks()
            root.destroy()
            return
        unlocking = False
        status.set("")
        for entry in entries:
            entry.configure(state="normal")
        cancel_button.configure(state="normal")
        submit_button.configure(state="normal")
        messagebox.showerror("Could not unlock", str(error), parent=root)
        password_entry.focus_set()

    def submit() -> None:
        nonlocal unlocking
        if unlocking:
            return
        entered = password.get()
        if creating and entered != confirmation.get():
            messagebox.showerror(
                "Passwords do not match",
                "Enter the same password twice.",
                parent=root,
            )
            return
        if creating and len(entered) < 8:
            messagebox.showerror(
                "Password too short",
                "Use at least 8 characters.",
                parent=root,
            )
            return
        password.set("")
        confirmation.set("")
        unlocking = True
        status.set("Encrypting local secrets…" if creating else "Unlocking…")
        for entry in entries:
            entry.configure(state="disabled")
        cancel_button.configure(state="disabled")
        submit_button.configure(state="disabled")

        def unlock_in_background() -> None:
            try:
                secrets.unlock(entered, create_if_missing=creating)
            except Exception as exc:
                results.put(exc)
            else:
                results.put(None)

        threading.Thread(
            target=unlock_in_background,
            name="kinveil-secret-unlock",
            daemon=True,
        ).start()
        root.after(40, finish_unlock)

    buttons = tk.Frame(root)
    buttons.grid(row=next_row + 1, column=0, columnspan=2, pady=(9, 16))
    cancel_button = tk.Button(buttons, text="Cancel", command=close, width=10)
    cancel_button.pack(side="left", padx=6)
    submit_button = tk.Button(
        buttons, text="Create" if creating else "Unlock", command=submit, width=10
    )
    submit_button.pack(side="left", padx=6)
    root.bind("<Return>", lambda _event: submit())
    root.protocol("WM_DELETE_WINDOW", close)
    root.eval("tk::PlaceWindow . center")
    password_entry.focus_set()
    root.mainloop()
    return bool(unlocked)


def _prompt_master_password(secrets: EncryptedSQLiteSecretStore) -> bool:
    creating = not secrets.initialized
    for _attempt in range(3):
        try:
            entered = getpass.getpass(
                "Create Kinveil master password: " if creating else "Kinveil master password: "
            )
        except EOFError:
            return False
        if not entered:
            return False
        if creating:
            if len(entered) < 8:
                print("Master password must contain at least 8 characters.")
                continue
            try:
                confirmation = getpass.getpass("Confirm master password: ")
            except EOFError:
                return False
            if entered != confirmation:
                print("Master passwords do not match.")
                continue
        try:
            secrets.unlock(entered, create_if_missing=creating)
        except InvalidMasterPasswordError as exc:
            print(str(exc))
            continue
        return True
    return False
