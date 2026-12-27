"""Contracts for release, packaging, and distribution correctness."""

from pathlib import Path

from speaker_recognition.client import SyncSpeakerRecognitionClient

ROOT = Path(__file__).parents[1]


def test_manual_release_uses_builtin_token_and_explicit_target_version() -> None:
    workflow = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
    assert "secrets.PAT" not in workflow
    assert "contents: write" in workflow
    assert "GH_TOKEN: ${{ github.token }}" in workflow
    assert 'description: "Release version (X.Y.Z)"' in workflow
    assert 'gh release create "$VERSION"' in workflow
    assert "semantic-release" not in workflow
    assert "scripts/set_release_version.py" in workflow


def test_manual_release_is_hard_pinned_to_master_and_source_sha() -> None:
    workflow = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
    assert "if: github.ref == 'refs/heads/master'" in workflow
    assert workflow.count("ref: master") >= 2
    assert 'sha=$(git rev-parse HEAD)' in workflow
    assert "Refuse to publish from a stale source commit" in workflow
    assert 'git push origin HEAD:master' in workflow
    assert '--target "$RELEASE_SHA"' in workflow
    assert '--target "$GITHUB_SHA"' not in workflow


def test_release_builds_and_verifies_images_before_exposing_addon_version() -> None:
    """Supervisor cannot see a new config version until its image tags exist."""
    workflow = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")

    assert "Build amd64 add-on" not in workflow  # matrix expands this at runtime
    assert "Build ${{ matrix.arch }} add-on" in workflow
    assert "amd64-speaker-recognition-addon:$VERSION" in workflow
    assert "aarch64-speaker-recognition-addon:$VERSION" in workflow
    assert "Verify published image manifests" in workflow
    assert "Commit version only after installable images exist" in workflow
    assert workflow.index("Verify published image manifests") < workflow.index(
        "git push origin HEAD:master"
    )
    assert "No version bump or GitHub release has been published" in workflow


def test_normal_release_does_not_depend_on_post_publish_trigger() -> None:
    """The recovery publisher must not start a second release-time build race."""
    publish = (ROOT / ".github/workflows/publish.yml").read_text(encoding="utf-8")
    assert "name: Republish release" in publish
    assert "types:\n      - published" not in publish
    assert "Recovery-only workflow" in publish


def test_republish_jobs_checkout_immutable_release_tag() -> None:
    workflow = (ROOT / ".github/workflows/publish.yml").read_text(encoding="utf-8")
    assert workflow.count("ref: ${{ needs.version.outputs.version }}") == 3
    assert "uv sync --locked --all-groups" in workflow
    assert "gh release upload" in workflow


def test_addon_consumes_the_images_release_workflow_builds() -> None:
    config = (ROOT / "speaker_recognition_addon/config.yaml").read_text(
        encoding="utf-8"
    )
    release = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
    assert "image: ghcr.io/conorod1992/{arch}-speaker-recognition-addon" in config
    image_name = (
        "ghcr.io/${{ github.repository_owner }}/"
        "${{ matrix.arch }}-speaker-recognition-addon"
    )
    assert image_name in release


def test_compose_uses_fork_image_and_requires_authentication() -> None:
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "ghcr.io/conorod1992/speaker-recognition:latest" in compose
    assert "ghcr.io/eulemitkeule/speaker-recognition" not in compose
    assert "API_TOKEN=${API_TOKEN:?" in compose
    assert "ALLOW_INSECURE_REMOTE=false" in compose
    assert "./embeddings:/data/embeddings" in compose


def test_standalone_container_has_valid_package_metadata_and_persistent_volume() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "COPY pyproject.toml README.md LICENSE.md ./" in dockerfile
    assert 'VOLUME ["/data/embeddings"]' in dockerfile
    assert "EMBEDDINGS_DIR=/data/embeddings" in dockerfile


def test_environment_example_matches_runtime_names_and_secure_defaults() -> None:
    env_example = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "EMBEDDINGS_DIR=" in env_example
    assert "EMBEDDINGS_PATH=" not in env_example
    assert "API_TOKEN=" in env_example
    assert "ALLOW_INSECURE_REMOTE=false" in env_example


def test_readme_examples_match_current_api_and_storage_contract() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "./embeddings:/data/embeddings" in readme
    assert "./embeddings:/app/embeddings" not in readme
    assert '"audio_input"' not in readme
    assert "Authorization: Bearer YOUR_TOKEN" in readme
    assert 'api_token="replace-with-the-backend-token"' in readme
    assert "[MIT License](LICENSE.md)" in readme
    assert "python-3.9-blue" in readme
    assert "supports Python 3.9." in readme


def test_packaged_client_can_authenticate_remote_backend() -> None:
    client = SyncSpeakerRecognitionClient(
        "http://speaker-recognition.example:8099",
        api_token="secret-token",
    )
    http_client = client._ensure_client()
    try:
        assert http_client.headers["Authorization"] == "Bearer secret-token"
    finally:
        client.close()


def test_python39_release_packaging_uses_a_supported_runner() -> None:
    from pathlib import Path

    for name in ("release.yml", "publish.yml"):
        source = (Path(__file__).parents[1] / ".github/workflows" / name).read_text(encoding="utf-8")
        package = source.split("\n  package:\n", 1)[1].split("\n  docker:\n", 1)[0]
        assert "runs-on: ubuntu-24.04" in package
        assert 'python-version: "3.9"' in package


def test_release_requires_all_source_checks_before_publishing() -> None:
    workflows = ROOT / ".github/workflows"
    release = (workflows / "release.yml").read_text(encoding="utf-8")
    gates = {
        "check-code": "quality",
        "check-ui": "integration-quality",
        "check-ha": "real-ha",
        "check-addon": "addon-acceptance",
        "check-bridge": "real-ha-addon-bridge",
    }
    for job, workflow in gates.items():
        gate = release.split(f"  {job}:\n", 1)[1].split("\n\n", 1)[0]
        assert f"uses: ./.github/workflows/{workflow}.yml" in gate
        assert "continue-on-error" not in gate
        source = (workflows / f"{workflow}.yml").read_text(encoding="utf-8")
        assert "  workflow_call:" in source
    assert "release_gate: true" in release
    assert f"  prepare:\n    needs: [{', '.join(gates)}]" in release
    assert 'if [[ "$(git rev-parse HEAD)" != "$GITHUB_SHA" ]]' in release
    for job in ("package", "docker", "build-addon"):
        assert f"  {job}:\n    needs: prepare" in release


def test_harness_compatibility_constraint_is_scoped_to_affected_version() -> None:
    file = "tests_real_ha/constraints-0.13.375.txt"
    assert "habluetooth==9.0.0" in (ROOT / file).read_text(encoding="utf-8")
    workflows = ROOT / ".github/workflows"
    for job in ("real-ha", "real-ha-addon-bridge"):
        text = (workflows / f"{job}.yml").read_text(encoding="utf-8")
        assert "outputs.harness-version == '0.13.375'" in text
        setting = f'PIP_CONSTRAINT=$GITHUB_WORKSPACE/{file}" >> "$GITHUB_ENV"'
        assert text.index(setting) < text.index("python -m pip install")
    probe = (workflows / "real-ha.yml").read_text(encoding="utf-8")
    assert """inputs.release_gate && '["stable"]'""" in probe


def test_readme_profile_api_examples_follow_the_request_schema() -> None:
    import json
    from speaker_recognition.models import ProfileSyncRequest, TrainingRequest

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    def example(section: str, language: str) -> str:
        return readme.split(section, 1)[1].split(f"```{language}\n", 1)[1].split("```", 1)[0]

    training = TrainingRequest.model_validate_json(example("## `POST /train`", "json"))
    assert training.transaction and training.transaction.expected_revision is None
    assert len({row.audio.audio_data for row in training.voice_samples}) >= 3
    sync = ProfileSyncRequest.model_validate(json.loads(example("## `POST /profiles/sync`", "json")))
    assert sync.desired_users == ["Alice"] and "Bob" in (sync.remove_revisions or {})
    client = example("# Python client", "python")
    compile(client, "README.md", "exec")
    assert 'result.user_id if result.accepted else "Unknown"' in client
    assert "result.confidence:.2%" not in client


def test_wheel_discovers_only_the_public_package():
    """The separate Supervisor copy is an image build input."""
    import json
    from setuptools import find_namespace_packages

    config = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    find = config.split("[tool.setuptools.packages.find]", 1)[1]
    include = json.loads(next(line.split("=", 1)[1] for line in find.splitlines()
                              if line.startswith("include = ")))
    packages = find_namespace_packages(where=str(ROOT), include=include)
    assert "speaker_recognition" in packages
    assert all(package.split(".")[0] == "speaker_recognition" for package in packages)
