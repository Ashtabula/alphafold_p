"""Reproducible native Apple Silicon macOS environment bootstrap for AlphaFold 2."""
import argparse
import os
import pathlib
import platform
import subprocess
import sys
import urllib.request
import venv

STEREO_CHEMICAL_PROPS_URLS = (
    "https://git.scicore.unibas.ch/schwede/openstructure/-/raw/"
    "7102c63615b64735c4941278d92b554ec94415f8/modules/mol/alg/src/"
    "stereo_chemical_props.txt",
    "https://raw.githubusercontent.com/sokrypton/alphafold/main/"
    "alphafold/common/stereo_chemical_props.txt",
)


def download_stereo_chemical_props(repo_root: pathlib.Path) -> pathlib.Path:
  target = repo_root / "alphafold" / "common" / "stereo_chemical_props.txt"
  if target.exists() and target.stat().st_size > 0:
    print(f"stereo_chemical_props.txt already present: {target} ({target.stat().st_size} bytes)")
    return target
  last_err = None
  for url in STEREO_CHEMICAL_PROPS_URLS:
    print(f"Downloading stereo_chemical_props.txt from {url} -> {target}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8.7.1"})
    try:
      with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
      if b"N-CA" in data and b"ALA" in data:
        target.write_bytes(data)
        print(f"Downloaded {target.stat().st_size} bytes.", flush=True)
        return target
    except Exception as exc:
      print(f"Failed from {url}: {exc}", flush=True)
      last_err = exc
  raise RuntimeError(f"Could not download stereo_chemical_props.txt: {last_err}")


def main() -> int:
  parser = argparse.ArgumentParser(
      description="Set up native Apple Silicon macOS environment for AlphaFold 2."
  )
  parser.add_argument(
      "--venv-dir",
      default=os.path.join(
          os.environ.get("LOOP_BUILD_ROOT", str(pathlib.Path.cwd() / ".venv-macos")),
          "venv",
      ),
      help="Target virtual environment directory.",
  )
  parser.add_argument(
      "--skip-install",
      action="store_true",
      help="Only fetch required chemical property assets and verify environment.",
  )
  args = parser.parse_args()

  repo_root = pathlib.Path(__file__).resolve().parent.parent
  print(f"Repo root: {repo_root}")
  print(f"Host: {platform.platform()} ({platform.machine()})")
  download_stereo_chemical_props(repo_root)

  if not args.skip_install:
    venv_path = pathlib.Path(args.venv_dir)
    if not (venv_path / "bin" / "python").exists():
      print(f"Creating venv at {venv_path}...", flush=True)
      venv.create(str(venv_path), with_pip=True)
    vpy = str(venv_path / "bin" / "python")
    req_file = str(repo_root / "requirements-macos.txt")
    subprocess.run([vpy, "-m", "pip", "install", "--upgrade", "pip", "wheel", "setuptools<72.0.0"], check=True)
    subprocess.run([vpy, "-m", "pip", "install", "-r", req_file], check=True)

  return 0


if __name__ == "__main__":
  raise SystemExit(main())
