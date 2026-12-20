# Next

Status as of 2026-12-20. Branch: `refactor/finish-seams-flatpak-6.11` (pushed, no PR yet).

## Open

- [ ] Check whether the real app crashes on quit after a copy: run it on Wayland (and
      X11), copy a sticker, quit, look for a segfault in the terminal. The same exit
      pattern crashes under `QT_QPA_PLATFORM=offscreen`; real platforms are untested.
      Avoid clearing the clipboard on quit, since that could wipe the copied sticker.
- [ ] Try the app by hand with `torch` and `sam2` installed: load, click, balloon,
      save, copy, switch model. Only the automated tests have been run.
- [ ] Build the Flatpak on KDE runtime 6.11 (`make flatpak-install`). The bump is
      untested; check that the BaseApp still ships Python 3.13 for the cp313 torch wheel.
- [ ] Merge the branch into `main` and push (local `main` is 9 commits ahead of origin;
      the branch includes those commits).
- [ ] Drop `stash@{0}` after the merge; its source files are all in the refactor commit.

## Done

- [x] Segfault at interpreter exit after `tests/test_clipboard.py`: a fixture in
      `tests/conftest.py` now clears the clipboard after each test.

## Run tests

    QT_QPA_PLATFORM=offscreen pytest

Needs `pytest`, `pytest-qt` and the packages in `requirements.txt`. The tests pass
without `sam2`.
