from pathlib import Path
from unittest.mock import patch
import shutil
import pytest
from lexical_pipeline.result_archive import archive_tree, snapshot


def paths(tmp_path):
    source=tmp_path/'run';source.mkdir();(source/'meta').mkdir();(source/'meta/config.json').write_text('{"frozen":true}')
    (source/'array.bin').write_bytes(bytes(range(256)))
    return source,tmp_path/'archive/run',tmp_path/'receipts/run.json'


def test_verified_archive_preserves_bytes_and_old_path_and_resumes(tmp_path):
    source,dest,receipt=paths(tmp_path)
    (source/'link').symlink_to('array.bin')
    expected=snapshot(source)
    result=archive_tree(source,dest,receipt,allowed_root=tmp_path)
    assert result['status']=='PASS' and source.is_symlink() and source.resolve()==dest
    assert snapshot(source)==snapshot(dest)==expected
    assert archive_tree(source,dest,receipt,allowed_root=tmp_path)['status']=='PASS'


def test_refuses_overwrite_and_outside_collection(tmp_path):
    source,dest,receipt=paths(tmp_path);dest.mkdir(parents=True)
    with pytest.raises(FileExistsError):archive_tree(source,dest,receipt,allowed_root=tmp_path)
    with pytest.raises(ValueError):archive_tree(source,tmp_path.parent/'elsewhere',receipt,allowed_root=tmp_path)
    assert source.is_dir() and not source.is_symlink()


def test_changed_source_never_published(tmp_path):
    source,dest,receipt=paths(tmp_path);copytree=shutil.copytree
    def corrupt(*args,**kwargs):
        result=copytree(*args,**kwargs)
        (source/'array.bin').write_bytes(b'changed by another process')
        return result
    with patch('lexical_pipeline.result_archive.shutil.copytree',side_effect=corrupt):
        with pytest.raises(RuntimeError):archive_tree(source,dest,receipt,allowed_root=tmp_path)
    assert not dest.exists() and not source.is_symlink() and receipt.exists()


def test_open_file_and_external_relative_symlink_are_rejected(tmp_path):
    source,dest,receipt=paths(tmp_path)
    with (source/'array.bin').open('rb'):
        with pytest.raises(RuntimeError,match='Open result'):archive_tree(source,dest,receipt,allowed_root=tmp_path)
    (tmp_path/'external').write_text('external');(source/'link').symlink_to('../external')
    with pytest.raises(ValueError,match='relative link'):archive_tree(source,dest,receipt,allowed_root=tmp_path)
    assert not dest.exists()


def test_partial_nfs_cleanup_resumes_without_losing_archive(tmp_path):
    import errno
    source,dest,receipt=paths(tmp_path);expected=snapshot(source)
    remove=shutil.rmtree;attempts=[]
    def delayed(path):
        attempts.append(path)
        if len(attempts)==1:
            (path/'array.bin').unlink()
            raise OSError(errno.ENOTEMPTY, 'Delayed NFS directory update')
        return remove(path)
    with patch('lexical_pipeline.result_archive.shutil.rmtree',side_effect=delayed):
        assert archive_tree(source,dest,receipt,allowed_root=tmp_path)['status']=='PASS'
    assert len(attempts)==2 and snapshot(dest)==expected and source.is_symlink()


def test_changed_cleanup_copy_is_preserved(tmp_path):
    import errno
    source,dest,receipt=paths(tmp_path)
    def changed(path):
        (path/'unexpected').write_text('preserve me')
        raise OSError(errno.ENOTEMPTY, 'Concurrent unexpected write')
    with patch('lexical_pipeline.result_archive.shutil.rmtree',side_effect=changed):
        with pytest.raises(RuntimeError,match='Changed temporary'):
            archive_tree(source,dest,receipt,allowed_root=tmp_path)
    assert (dest.with_name(dest.name+'.verified-copy')/'unexpected').read_text()=='preserve me'
    assert snapshot(source)==snapshot(dest)
