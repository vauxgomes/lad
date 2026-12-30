import pytest

from next_tag import next_tag, read_version


@pytest.mark.parametrize('version, tags', [
    ('0.8.0', ['v0.6', 'v0.7']),
    ('0.7.1', ['v0.7']),
    ('0.10.0', ['v0.9.0', 'v0.7']),
    ('1.0.0', []),
    ('0.8.0', ['v0.7', 'nightly', 'v9-beta', 'v2.0.0rc1']),
])
def test_new_version_gets_a_tag(version, tags):
    assert next_tag(version, tags) == f'v{version}'


@pytest.mark.parametrize('version, tags', [
    ('0.8.0', ['v0.7', 'v0.8.0']),
    ('0.7.0', ['v0.6', 'v0.7']),
    ('0.8.0', ['v0.8.0', 'v0.9.0']),
])
def test_existing_tag_is_not_created_again(version, tags):
    assert next_tag(version, tags) is None


@pytest.mark.parametrize('version, tags', [('0.6.1', ['v0.7']), ('0.9.0', ['v0.10.0', 'v0.8.0'])])
def test_lower_version_is_refused(version, tags):
    with pytest.raises(ValueError, match='lower than the last tag'):
        next_tag(version, tags)


@pytest.mark.parametrize('version', ['0.8', '0.8.0.1', '0.8.0rc1', 'v0.8.0', '0.08.0', '', '0.8.0\n', '0.8.0; ls'])
def test_invalid_version_is_refused(version):
    with pytest.raises(ValueError, match='X.Y.Z'):
        next_tag(version, ['v0.7'])


def test_reads_the_version_without_running_the_package():
    assert read_version("import missing_package\n__version__ = '1.2.3'\n") == '1.2.3'

    with pytest.raises(ValueError, match='not found'):
        read_version('x = 1')
