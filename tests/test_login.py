"""Tests for ``k2m login``: signing in through the browser, without copying tokens."""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest
from click import unstyle
from typer.testing import CliRunner

from k2m import login
from k2m.cli import login_cmd
from k2m.cli.app import app
from k2m.errors import KaggleError, ModalError
from k2m.kaggle.auth import find_credentials, find_username, signed_in_username
from tests.kaggle_fakes import FakeKaggle

SECRET = "as-very-secret"
SIGNED_OUT = (1, "Error: Token missing. Could not authenticate client.")


def save_kaggle_login(home: Path, username: str = "me") -> Path:
    """What ``kaggle auth login`` leaves behind."""
    path = home / ".kaggle" / "credentials.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"username": username, "access_token": SECRET}))
    path.chmod(0o600)
    return path


class Browser:
    """Plays the person in the browser and the platforms' sign-in commands."""

    def __init__(self, home: Path) -> None:
        """Start signed out everywhere."""
        self.home = home
        self.workspace: str | None = None  # where this computer is signed in
        self.token_workspace = "team"  # what the person picks for Kaggle's token
        self.exit_code = 0
        self.opened: list[str] = []
        self.token_env: dict[str, str] = {}

    def run(self, command: Sequence[str], env: Mapping[str, str]) -> int:
        """Stand in for :func:`k2m.login.interact`."""
        words = " ".join(command)
        if self.exit_code:
            return self.exit_code
        if "auth login" in words:
            self.opened.append("kaggle")
            save_kaggle_login(self.home)
        elif "setup" in words:
            self.opened.append("modal")
            self.workspace = "team"
        else:
            assert "token new" in words
            self.opened.append("token")
            self.token_env = dict(env)
            Path(env["MODAL_CONFIG_PATH"]).write_text(
                f'[k2m-kaggle]\ntoken_id = "ak-new"\ntoken_secret = "{SECRET}"\nactive = true\n'
            )
        return 0

    def ask(self, command: Sequence[str], env: Mapping[str, str]) -> tuple[int, str]:
        """Stand in for :func:`k2m.login.capture`."""
        assert "info" in command
        name = self.token_workspace if "MODAL_CONFIG_PATH" in env else self.workspace
        return (0, f"Token: ak-x\nWorkspace: {name} (ac-1)") if name else SIGNED_OUT


@pytest.fixture
def browser(tmp_path: Path) -> Browser:
    """A person without any sign-in."""
    return Browser(tmp_path)


# ------------------------------------------------------------------ Kaggle
def test_browser_sign_in_is_found_and_knows_the_username(tmp_path: Path) -> None:
    path = save_kaggle_login(tmp_path)
    assert find_credentials({}, tmp_path).path == path
    assert find_username(None, {}, tmp_path) == "me"
    assert find_username("other", {}, tmp_path) == "other"
    # The Kaggle CLI prefers a token file, whose account the sign-in says nothing about.
    (tmp_path / ".kaggle" / "access_token").write_text("x")
    assert signed_in_username({}, tmp_path) is None


@pytest.mark.parametrize("text", ["not json", "{}", '{"username": 5}'])
def test_damaged_sign_in_has_no_username(tmp_path: Path, text: str) -> None:
    save_kaggle_login(tmp_path).write_text(text)
    assert signed_in_username({}, tmp_path) is None


def test_only_a_missing_sign_in_leads_to_the_browser(tmp_path: Path) -> None:
    assert not login.kaggle_works(FakeKaggle().cli(), {}, tmp_path)
    save_kaggle_login(tmp_path)
    refused = FakeKaggle().on("list", output="401 - Unauthorized", code=1)
    assert not login.kaggle_works(refused.cli(), {}, tmp_path)
    offline = FakeKaggle().on("list", output="Failed to resolve 'www.kaggle.com'", code=1)
    with pytest.raises(KaggleError):
        login.kaggle_works(offline.cli(), {}, tmp_path)


def test_old_token_that_hides_the_sign_in_is_named(tmp_path: Path, browser: Browser) -> None:
    refused = FakeKaggle().on("list", output="401 - Unauthorized", code=1).cli()
    with pytest.raises(KaggleError, match="did not accept"):
        login.sign_in_to_kaggle(refused, {}, run=browser.run, home=tmp_path)
    with pytest.raises(KaggleError, match="older token") as info:
        login.sign_in_to_kaggle(refused, {"KAGGLE_API_TOKEN": "x"}, run=browser.run, home=tmp_path)
    assert "KAGGLE_" in (info.value.hint or "")
    old = tmp_path / ".kaggle" / "access_token"
    old.write_text("x")
    with pytest.raises(KaggleError, match="older token") as info:
        login.sign_in_to_kaggle(refused, {}, run=browser.run, home=tmp_path)
    assert str(old) in (info.value.hint or "")
    assert old.exists()  # k2m names it, and leaves deleting to its owner


def test_username_comes_from_kaggle_if_nothing_else_knows_it(tmp_path: Path) -> None:
    shown = FakeKaggle().on("config", "view", output="- path: None\n- username: me\n- proxy: None")
    assert login.kaggle_username(shown.cli(), None, {}, tmp_path) == "me"
    unknown = FakeKaggle().on("config", "view", output="- username: None")
    with pytest.raises(KaggleError, match="which Kaggle account"):
        login.kaggle_username(unknown.cli(), None, {}, tmp_path)


# ------------------------------------------------------------------- Modal
@pytest.mark.parametrize(
    ("answer", "kind"),
    [
        ((1, "/usr/bin/python: No module named modal"), "missing_sdk"),
        ((1, "Could not connect to the Modal server."), "network"),
        ((1, ""), "network"),
    ],
)
def test_modal_problems_that_signing_in_would_not_fix(answer: tuple[int, str], kind: str) -> None:
    with pytest.raises(ModalError) as info:
        login.modal_workspace({}, ask=lambda command, env: answer)
    assert info.value.kind == kind


def test_unreadable_workspace_is_an_error() -> None:
    with pytest.raises(ModalError, match="which Modal workspace"):
        login.modal_workspace({}, ask=lambda command, env: (0, "something new"))


def test_modal_variables_that_hide_the_sign_in_are_named(browser: Browser) -> None:
    with pytest.raises(ModalError) as info:
        login.sign_in_to_modal(
            {"MODAL_TOKEN_ID": "x"}, run=browser.run, ask=lambda command, env: SIGNED_OUT
        )
    assert "MODAL_TOKEN_ID" in (info.value.hint or "")


def test_token_for_kaggle_is_separate_and_leaves_nothing_behind(browser: Browser) -> None:
    env = {"MODAL_TOKEN_ID": "mine", "MODAL_PROFILE": "mine", "PATH": "/bin"}
    values = login.modal_token_for_kaggle(env, "team", run=browser.run, ask=browser.ask)
    assert values == {"MODAL_TOKEN_ID": "ak-new", "MODAL_TOKEN_SECRET": SECRET}
    assert "MODAL_TOKEN_ID" not in browser.token_env and "MODAL_PROFILE" not in browser.token_env
    assert browser.token_env["PATH"] == "/bin"
    assert not Path(browser.token_env["MODAL_CONFIG_PATH"]).parent.exists()


def test_token_for_another_workspace_is_refused(browser: Browser) -> None:
    browser.token_workspace = "private"
    with pytest.raises(ModalError, match="'private'") as info:
        login.modal_token_for_kaggle({}, "team", run=browser.run, ask=browser.ask)
    assert "ak-new" in (info.value.hint or "") and SECRET not in str(info.value)
    assert not Path(browser.token_env["MODAL_CONFIG_PATH"]).parent.exists()


def test_cancelled_token_is_an_error(browser: Browser) -> None:
    browser.exit_code = 1
    with pytest.raises(ModalError, match="did not create"):
        login.modal_token_for_kaggle({}, "team", run=browser.run, ask=browser.ask)


def test_real_commands_are_run() -> None:
    assert login.interact([sys.executable, "-c", "raise SystemExit(3)"], login.current_env()) == 3
    code, output = login.capture([sys.executable, "-c", "print('hi')"], login.current_env())
    assert (code, output) == (0, "hi")


# ----------------------------------------------------------------- command
class Accounts:
    """The command with a fake browser, a fake Kaggle and an empty home folder."""

    def __init__(self, home: Path, browser: Browser) -> None:
        """Start without a storage token on Kaggle."""
        self.home = home
        self.browser = browser
        self.uploaded: list[dict[str, str]] = []
        self.kaggle = FakeKaggle().on("list")
        self.has_token = False

    def invoke(self, *args: str) -> tuple[int, str]:
        """Run ``k2m login``."""
        self.kaggle.rules = [rule for rule in self.kaggle.rules if "status" not in rule[0]]
        if self.has_token:
            self.kaggle.on("status", output="ready")
        else:
            self.kaggle.on("status", output="404 - Not Found", code=1)
        result = CliRunner().invoke(app, ["login", *args])
        return result.exit_code, " ".join(unstyle(result.output).split())


@pytest.fixture
def accounts(tmp_path: Path, browser: Browser, monkeypatch: pytest.MonkeyPatch) -> Accounts:
    """Everything faked, in an empty folder."""
    found = Accounts(tmp_path, browser)
    for name in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_CONFIG_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(login_cmd, "make_cli", found.kaggle.cli)

    real_token, real_modal = login.modal_token_for_kaggle, login.sign_in_to_modal
    real_kaggle, real_workspace = login.sign_in_to_kaggle, login.modal_workspace
    monkeypatch.setattr(
        login, "sign_in_to_kaggle", lambda cli, env: real_kaggle(cli, env, run=browser.run)
    )
    monkeypatch.setattr(
        login, "modal_workspace", lambda env, ask=browser.ask: real_workspace(env, ask=ask)
    )
    monkeypatch.setattr(
        login, "sign_in_to_modal", lambda env: real_modal(env, run=browser.run, ask=browser.ask)
    )
    monkeypatch.setattr(
        login,
        "modal_token_for_kaggle",
        lambda env, name: real_token(env, name, run=browser.run, ask=browser.ask),
    )
    monkeypatch.setattr(
        login_cmd,
        "upload_secrets",
        lambda cli, username, values: found.uploaded.append({"username": username, **values}),
    )
    return found


def test_new_user_signs_in_three_times(accounts: Accounts) -> None:
    code, text = accounts.invoke()
    assert code == 0, text
    assert accounts.browser.opened == ["kaggle", "modal", "token"]
    assert accounts.uploaded == [
        {"username": "me", "MODAL_TOKEN_ID": "ak-new", "MODAL_TOKEN_SECRET": SECRET}
    ]
    assert "signed in as me" in text and "signed in to team" in text and "k2m init" in text
    assert SECRET not in text


def test_what_already_works_is_skipped(accounts: Accounts) -> None:
    save_kaggle_login(accounts.home)
    accounts.browser.workspace, accounts.has_token = "team", True
    code, text = accounts.invoke()
    assert code == 0 and accounts.browser.opened == [] and accounts.uploaded == []
    assert "--renew" in text
    code, _ = accounts.invoke("--renew")
    assert code == 0 and accounts.browser.opened == ["token"] and len(accounts.uploaded) == 1


def test_nothing_is_stored_for_the_wrong_workspace(accounts: Accounts) -> None:
    accounts.browser.token_workspace = "private"
    code, text = accounts.invoke()
    assert code == 2 and "private" in text and accounts.uploaded == []
    assert SECRET not in text


def test_hugging_face_storage_asks_for_its_token(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
) -> None:
    (accounts.home / "train.py").touch()
    (accounts.home / "k2m.yaml").write_text(
        "run_name: demo\nscript: train.py\nkaggle:\n  username: me\n"
        "storage:\n  backend: hf_hub\n  repo_id: me/ckpts\n"
    )
    monkeypatch.setattr("getpass.getpass", lambda prompt="": "hf_secret")
    code, text = accounts.invoke()
    assert code == 0, text
    assert accounts.uploaded == [{"username": "me", "HF_TOKEN": "hf_secret"}]
    assert "token" not in accounts.browser.opened and "k2m run" in text
    assert "hf_secret" not in text


def test_problems_while_checking_kaggle_are_not_hidden(accounts: Accounts) -> None:
    save_kaggle_login(accounts.home)
    accounts.browser.workspace = "team"
    accounts.kaggle.on("status", output="500 - Server Error", code=1)
    result = CliRunner().invoke(app, ["login"])
    assert result.exit_code == 2 and accounts.uploaded == []


def test_ctrl_c_says_how_to_go_on(accounts: Accounts, monkeypatch: pytest.MonkeyPatch) -> None:
    def stop(cli: object, env: object) -> None:
        """The person presses Ctrl+C."""
        raise KeyboardInterrupt

    monkeypatch.setattr(login, "sign_in_to_kaggle", stop)
    code, text = accounts.invoke()
    assert code == 2 and "continues where you were" in text
