# IMBA

IMBA (Intermodel Benchmark & Architecture Inspector) is a local Gradio web app
for profiling hardware and inspecting, validating, and evaluating local model
checkpoints. The installed launcher opens the web UI in your browser.

## Windows installer and first run

Install `dist\IMBA-Setup.exe` and launch IMBA from the Start menu or desktop
shortcut. The installer contains the small launcher and application source,
not PyTorch or the large application dependencies.

On the first launch, IMBA detects the installed display adapter, creates a
managed Python environment, installs a matching PyTorch runtime, then installs
the app requirements. Installer progress is printed in the launcher console.
If an accelerator runtime cannot be installed or verified, setup installs the
CPU runtime and reports that throughput will be lower.

The managed environment and its setup record are kept under:

```text
%LOCALAPPDATA%\IMBA\venv
%LOCALAPPDATA%\IMBA\setup_state.json
```

IMBA checks the GPU signature on launch and reuses the environment when the
hardware/backend and app requirements have not changed. Replacing the app
files therefore does not redownload the PyTorch runtime. The downloaded
environment is kept separately from the installed app under
`%LOCALAPPDATA%\Programs\IMBA`.

Python 3.12 is preferred. The launcher tries `py -3.12` first, then `python`
from `PATH`; install Python 3.12 or newer from
<https://www.python.org/downloads/windows/> if neither is available.
AMD's current Windows ROCm PyTorch wheels require Python 3.12. Its SDK and
framework wheels are fetched from AMD's release-specific `repo.radeon.com`
release rather than a generic pip package index; see
[AMD's Windows PyTorch installation guide](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/windows/install-pytorch.html).

To explicitly change or repair the runtime, run the installed `IMBA.exe` with
one of:

```powershell
.\IMBA.exe --reconfigure-gpu
.\IMBA.exe --backend auto
.\IMBA.exe --backend cuda
.\IMBA.exe --backend rocm-gfx110x
.\IMBA.exe --backend rocm-gfx120x
.\IMBA.exe --backend cpu
```

`--backend auto` is the default. Supported backend overrides are `cuda`,
`rocm-gfx110x` (RDNA 3), `rocm-gfx120x` (RDNA 4), and `cpu`. `--reconfigure-gpu`
forces reinstall of the selected accelerator runtime. A GPU runtime failure
falls back to CPU; setup records that successful fallback so it does not retry
the same failing GPU installation at every launch.

## Run from source

Install Python 3.12 or newer. To set up the source runtime, use the same
launcher commands from the project directory:

```powershell
python launcher.py
python launcher.py --backend cpu
python launcher.py --reconfigure-gpu --backend auto
```

The launcher creates the same `%LOCALAPPDATA%\IMBA` environment and starts
`app.py` with it. Enter a parent folder in **Search folder for models** and
click **Find models** (or press Enter). IMBA recursively lists folders
containing model checkpoint weights; choose the desired folder from **Model to
inspect**. Folders without a valid matching `config.json` are still listed
with a warning. IMBA first looks for that exact file in the local Hugging Face
cache, then uses the cached snapshot revision and repository reference to
download the matching `config.json` from Hugging Face. It checks the downloaded
file against the snapshot manifest before saving it beside the weights. If
neither source can be verified, IMBA leaves the model folder untouched and
explains what prevented recovery. Reports are written to the selected output
folder or, if omitted, beside the chosen model.

## Build the Windows installer

Install Python 3.12 (preferred) or a Python version supported by PyInstaller,
and install Inno Setup 6. The installer build does not need PyTorch, Gradio,
Transformers, or bitsandbytes:

```powershell
py -3.12 -m pip install -r packaging\build-requirements.txt
.\packaging\build_windows.ps1
```

The script falls back to `python` on `PATH` when the Python 3.12 launcher
target is not available. The final installer is `dist\IMBA-Setup.exe`; its
application executable is `dist\IMBA\IMBA.exe`.

## Tests

```powershell
python -m unittest discover -s tests -v
```
