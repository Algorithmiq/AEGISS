#!/usr/bin/env bash
# Install the system packages of the project, which .github/packages lists:
#   apt.txt, brew.txt          every job that builds the project (Ubuntu, macOS)
#   apt-<group>.txt, ...       the jobs of the test group <group> only (TEST_GROUP)
# One package per line (or several, separated by spaces); `#` starts a comment.
#
# Usage: system-packages.sh [--all] [--print]
#   --all    every list of the package manager, for every test group (the DevContainer)
#   --print  print the packages, one per line, instead of installing them
#
# The package manager is brew on macOS, apt-get elsewhere (SYSTEM_PACKAGES_MANAGER overrides it,
# SYSTEM_PACKAGES_DIR the directory of the lists). The template owns this script: `copier update`
# replaces it; the lists belong to the project. macOS ships bash 3.2: no mapfile, no ${var,,}.
set -euo pipefail

all=false
print=false
for arg in "$@"; do
  case "$arg" in
    --all) all=true ;;
    --print) print=true ;;
    *)
      echo "usage: $0 [--all] [--print]" >&2
      exit 2
      ;;
  esac
done

dir=${SYSTEM_PACKAGES_DIR:-$(cd "$(dirname "$0")/../packages" 2> /dev/null && pwd || echo .github/packages)}
if [ -z "${SYSTEM_PACKAGES_MANAGER:-}" ]; then
  case "$(uname -s)" in
    Darwin) SYSTEM_PACKAGES_MANAGER=brew ;;
    *) SYSTEM_PACKAGES_MANAGER=apt ;;
  esac
fi
manager=$SYSTEM_PACKAGES_MANAGER

lists=("$dir/$manager.txt")
if [ "$all" = true ]; then
  for list in "$dir/$manager"-*.txt; do
    if [ -f "$list" ]; then lists+=("$list"); fi
  done
elif [ -n "${TEST_GROUP:-}" ]; then
  lists+=("$dir/$manager-$TEST_GROUP.txt")
fi

packages=()
set -f # a package name is not a glob
for list in "${lists[@]}"; do
  if [ ! -f "$list" ]; then continue; fi
  # shellcheck disable=SC2013 # words: a line can hold several packages
  for package in $(sed -e 's/#.*//' "$list"); do
    packages+=("$package")
  done
done
set +f

# ${#packages[@]}, not "${packages[@]}": bash 3.2 calls an empty array unbound under set -u
if [ ${#packages[@]} -eq 0 ]; then
  if [ "$print" = false ]; then echo "No system package to install ($dir/$manager*.txt)"; fi
  exit 0
fi
if [ "$print" = true ]; then
  printf '%s\n' "${packages[@]}"
  exit 0
fi
echo "Installing with $manager: ${packages[*]}"
case "$manager" in
  apt)
    as_root() { if [ "$(id -u)" = 0 ]; then "$@"; else sudo "$@"; fi; }
    as_root apt-get update -q
    as_root env DEBIAN_FRONTEND=noninteractive apt-get install -y -q --no-install-recommends "${packages[@]}"
    ;;
  brew)
    # no update of the index, no cleanup, and no upgrade of the installed formulae that depend on
    # these: the slow parts of brew on a runner
    HOMEBREW_NO_AUTO_UPDATE=1 HOMEBREW_NO_INSTALL_CLEANUP=1 HOMEBREW_NO_INSTALLED_DEPENDENTS_CHECK=1 \
      brew install "${packages[@]}"
    ;;
  *)
    echo "unknown package manager $manager: apt or brew" >&2
    exit 2
    ;;
esac
