"""Model / dataset version validation (F11). No FastAPI import, so it is testable anywhere.

Rules:
  * A version string must match VERSION_RE (lowercase letters, digits, '.', '-'; 1-64 chars;
    starts with a letter or digit). This excludes path separators, '..', whitespace and case
    tricks, so a version can never point outside the artifact root.
  * A requested model version must be AVAILABLE: a directory under the artifact root with a
    manifest.json. Otherwise -> 404. It is never replaced by another version.
  * Only when NO version is requested is the configured served version used, and responses
    always state which version produced them.
  * Synthetic cohort exports / training data accept only the generator versions that exist.
"""
import re
from pathlib import Path

VERSION_RE = re.compile(r'^[a-z0-9][a-z0-9.-]{0,63}$')
GENERATOR_VERSIONS = ('synthetic-v1', 'synthetic-v2')


class VersionError(ValueError):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status
        self.message = message


def check_format(version, what='model version'):
    if not isinstance(version, str) or not VERSION_RE.fullmatch(version) or '..' in version:
        raise VersionError(422, f'Malformed {what}: must match {VERSION_RE.pattern}')
    return version


def available_versions(artifact_root):
    root = Path(artifact_root)
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir()
                  if p.is_dir() and VERSION_RE.fullmatch(p.name) and (p / 'manifest.json').is_file())


def resolve_model_version(requested, *, artifact_root, default):
    """Return the version to use, or raise VersionError (422 malformed, 404 unavailable)."""
    if requested is None or requested == '':
        version = default
        check_format(version, 'configured INTELLICARE_MODEL_VERSION')
        return version
    check_format(requested)
    if requested not in available_versions(artifact_root):
        raise VersionError(404, f'Model version {requested!r} is not available on this service '
                                f'(available: {", ".join(available_versions(artifact_root)) or "none"})')
    return requested


def check_generator_version(version):
    check_format(version, 'dataset version')
    if version not in GENERATOR_VERSIONS:
        raise VersionError(404, f'Unknown synthetic dataset version {version!r} (known: {", ".join(GENERATOR_VERSIONS)})')
    return version
