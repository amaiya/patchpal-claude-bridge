#!/usr/bin/env bash
# Build, check and upload a release to PyPI, then tag it.
#
# Usage: scripts/release.sh [--dry-run]
#
# The version comes from patchpal_claude_bridge/__init__.py. Before running:
# bump __version__, give it a dated "## X.Y.Z" heading in CHANGELOG.md, and commit.
# --dry-run does every check and the build, but doesn't upload or tag.
# Needs build and twine (pip install build twine) and a PyPI token, e.g. in ~/.pypirc
# or TWINE_USERNAME=__token__ TWINE_PASSWORD=pypi-...
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"
PACKAGE="patchpal-claude-bridge"
DRY_RUN=false
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=true

die() { echo "error: $*" >&2; exit 1; }

VERSION=$(sed -n 's/^__version__ = "\(.*\)"/\1/p' patchpal_claude_bridge/__init__.py)
[[ -n "$VERSION" ]] || die "couldn't read __version__ from patchpal_claude_bridge/__init__.py"
TAG="v$VERSION"
echo "Releasing $PACKAGE $VERSION"

# Git: committed, on main, and not already tagged.
[[ -z "$(git status --porcelain)" ]] || die "working tree has uncommitted changes"
[[ "$(git branch --show-current)" == "main" ]] || die "not on main"
git rev-parse -q --verify "refs/tags/$TAG" >/dev/null && die "tag $TAG already exists"

# Changelog: has a heading for this version that isn't marked unreleased.
HEADING=$(grep -m1 "^## $VERSION\b" CHANGELOG.md || true)
[[ -n "$HEADING" ]] || die "CHANGELOG.md has no '## $VERSION' heading"
[[ "$HEADING" != *unreleased* ]] || die "CHANGELOG.md still says '$HEADING'"

# PyPI never accepts the same version twice.
STATUS=$(curl -s -o /dev/null -w "%{http_code}" "https://pypi.org/pypi/$PACKAGE/$VERSION/json")
[[ "$STATUS" != "200" ]] || die "$PACKAGE $VERSION is already on PyPI"

"$PYTHON" -c "import build, twine" 2>/dev/null || die "run: $PYTHON -m pip install build twine"

echo "Running tests..."
"$PYTHON" -m pytest -q

echo "Building..."
rm -rf dist build
"$PYTHON" -m build
"$PYTHON" -m twine check --strict dist/*

if $DRY_RUN; then
    echo "Dry run: built and checked dist/ for $VERSION; nothing uploaded or tagged."
    exit 0
fi

read -r -p "Upload $PACKAGE $VERSION to PyPI? This can't be undone. [y/N] " answer
[[ "$answer" == [yY] ]] || die "cancelled"

"$PYTHON" -m twine upload dist/*

git tag -a "$TAG" -m "$PACKAGE $VERSION"
git push origin main "$TAG"
echo "Released $VERSION: https://pypi.org/project/$PACKAGE/$VERSION/"
