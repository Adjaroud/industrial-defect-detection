import numpy as np
import pytest
from PIL import Image
from scripts.audit_dataset import audit


def pair(root, name, mask, shade=50):
    Image.fromarray(np.full((4,5,3), shade, dtype=np.uint8)).save(root/f'{name}.png')
    Image.fromarray(mask).save(root/f'{name}_GT.png')


def test_counts_and_areas(tmp_path):
    healthy = np.zeros((4,5), dtype=np.uint8)
    defect = healthy.copy(); defect[1,2] = 255
    pair(tmp_path,'a',healthy); pair(tmp_path,'b',defect,shade=100)
    rows, summary = audit(tmp_path, expected=(2,1,1))
    assert summary['positive_fraction'] == .5
    assert summary['foreground_fraction'] == .025
    assert rows[1]['defect_fraction'] == .05


def test_missing_mask(tmp_path):
    Image.new('RGB',(5,4)).save(tmp_path/'a.png')
    with pytest.raises(ValueError,match='Missing masks'):
        audit(tmp_path,expected=None)


def test_wrong_shape(tmp_path):
    pair(tmp_path,'a',np.zeros((2,2),dtype=np.uint8))
    with pytest.raises(ValueError,match='dimensions'):
        audit(tmp_path,expected=None)


def test_nonbinary(tmp_path):
    pair(tmp_path,'a',np.full((4,5),127,dtype=np.uint8))
    with pytest.raises(ValueError,match='Nonbinary'):
        audit(tmp_path,expected=None)


def test_duplicate_conflict(tmp_path):
    mask=np.zeros((4,5),dtype=np.uint8)
    pair(tmp_path,'a',mask); mask[0,0]=255; pair(tmp_path,'b',mask)
    with pytest.raises(ValueError,match='conflicting masks'):
        audit(tmp_path,expected=None)


def test_count_mismatch(tmp_path):
    pair(tmp_path,'a',np.zeros((4,5),dtype=np.uint8))
    with pytest.raises(ValueError,match='expected'):
        audit(tmp_path,expected=(2,1,1))
