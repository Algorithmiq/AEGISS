{
  lib,
  mkShell,
  stdenv,
  python,

  # workflow tooling
  gh,
  gh-stack,
  git,
  just,
  lychee,
  openmpi,
  uv,
  writeShellScriptBin,
  zlib,
}:

let
  # gh finds its extensions only where `gh extension install` puts them, not on the PATH,
  # so it wouldn't see nixpkgs' gh-stack: this `gh` hands `gh stack` over to it.
  ghWithStack = writeShellScriptBin "gh" ''
    if [ "''${1:-}" = stack ]; then
      shift
      exec ${lib.getExe gh-stack} "$@"
    fi
    exec ${lib.getExe gh} "$@"
  '';
in
mkShell {
  # The tools that `uv sync` installs per project (ruff, ty, prek) are not listed.
  packages = [
    ghWithStack
    git
    just
    lychee
    # block2main, which the DMRG step runs as a subprocess, links against MPI
    openmpi
    python
    uv
  ];

  env = {
    # `[tool.uv] python-preference = "only-managed"` downloads interpreters that expect a
    # loader NixOS does not provide: use this shell's Python.
    UV_PYTHON_PREFERENCE = "only-system";
    UV_PYTHON = "${python}/bin/python";
  };

  # No `uv sync` here: entering the shell stays fast and works offline. Run
  # `uv sync --all-extras` once, and again when the lock changes.
  shellHook =
    # `python` puts its site-packages on PYTHONPATH, which would shadow the packages of the uv
    # environment, and which ty adds to its search paths.
    ''
      unset PYTHONPATH
    ''
    # manylinux wheels (numpy, ...) resolve libstdc++ and libz through the ambient loader
    # path, which is empty on NixOS.
    + lib.optionalString stdenv.hostPlatform.isLinux ''
      export LD_LIBRARY_PATH="${
        lib.makeLibraryPath [
          stdenv.cc.cc.lib
          zlib
        ]
      }''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    '';
}
