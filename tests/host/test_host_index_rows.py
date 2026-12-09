##########################################################################################
# tests/host/test_host_index_rows.py: Host.from_index and Host._index_rows
##########################################################################################

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from filecache import FCPath

from oops.host import (Host, HostError, HostIndexError, PdsHostError,
                       UnknownHostError, WrongHostError, _index_rows)
from tests.host._tables import write_table

VOLUMES = ['V1', 'V1', 'V1']


class _ByPosition(Host):
    """A host whose supplement lists the same files in the same order as its index."""

    NAME = 'by_position'

    @staticmethod
    def _detect_in_index(label: object) -> bool:
        return True


class _ByFile(_ByPosition):
    """A host whose supplement may list its files in another order."""

    NAME = 'by_file'
    MERGE_SUPPLEMENT_BY_FILE = True


class _FileNameKey(_ByPosition):
    """A host whose tables give the file in a FILE_NAME column alone."""

    NAME = 'file_name_key'
    INDEX_FILE_KEY = ('FILE_NAME',)
    SUPPLEMENT_FILE_KEY = ('FILE_NAME',)


class _NotMine(Host):
    """A host that recognizes no index."""

    NAME = 'not_mine'

    @staticmethod
    def _detect_in_index(label: object) -> bool:
        return False


class _ByRow(Host):
    """A host that recognizes an index only from a first row whose NUM is 1."""

    NAME = 'by_row'

    @staticmethod
    def _detect_in_row(row_dict: dict[str, Any]) -> bool:
        return bool(row_dict['NUM'] == '1')


def _index(directory: Path, files: str, *, stem: str = 'vol_index',
           volumes: list[str] | None = None, **columns: list[str]) -> Path:
    """Write an index that lists one file per letter of `files`; return its label."""

    return write_table(directory, stem,
                       {'VOLUME_ID': volumes or ['V1'] * len(files),
                        'FILE_SPECIFICATION_NAME': [f'DATA/{f}.LBL' for f in files],
                        **columns})


def _supplement(directory: Path, files: str, *, stem: str = 'vol_supplemental_index',
                volumes: list[str] | None = None, **columns: list[str]) -> Path:
    """Write a supplement that lists one file per letter of `files`; return its label."""

    return write_table(directory, stem,
                       {'VOLUME_ID': volumes or ['V1'] * len(files),
                        'FILE_SPECIFICATION_NAME': [f'DATA/{f}.IMG' for f in files],
                        **columns})


def _declare_null(label: Path, column: str, null: str) -> None:
    """Make the label declare `null` as the null value of an integer column."""

    text = label.read_text()
    label.write_text(text.replace(f'    NAME = {column}\n',
                                  f'    NAME = {column}\n    NULL_CONSTANT = {null}\n'))


def _column(rows: Iterator[dict[str, Any]], name: str) -> list[Any]:
    """The value of one column in each row."""

    return [str(row[name]).strip() for row in rows]

##########################################################################################
# Streaming
##########################################################################################

def test_the_index_is_read_a_chunk_at_a_time(tmp_path: Path,
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    """The table reader is asked for 100 rows at a time."""

    label = _index(tmp_path, 'AB')
    sizes = []
    iter_dicts = _index_rows.PdsTable.iter_dicts

    def recording(self: Any, chunk_rows: int, **kwargs: Any) -> Any:
        sizes.append(chunk_rows)
        return iter_dicts(self, chunk_rows, **kwargs)

    monkeypatch.setattr(_index_rows.PdsTable, 'iter_dicts', recording)
    list(Host._index_rows(label, supplement=None))

    assert sizes == [100]


def test_rows_are_read_as_the_iteration_reaches_them(tmp_path: Path) -> None:
    """A table file shorter than its label gives every row it holds, then the error."""

    label = write_table(tmp_path, 'vol_index', {'NUM': ['1', '2']}, label_rows=3)
    rows = Host._index_rows(label, supplement=None)

    assert str(next(rows)['NUM']) == '1'
    assert str(next(rows)['NUM']) == '2'
    with pytest.raises(HostIndexError, match='invalid index table .*vol_index.lbl'):
        next(rows)


def test_a_row_keeps_its_mask_flags(tmp_path: Path) -> None:
    """The mask is True for a value that the label declares null."""

    label = write_table(tmp_path, 'vol_index', {'NUM': ['-999']}, integers=('NUM',))
    _declare_null(label, 'NUM', '-999')
    row = next(Host._index_rows(label, supplement=None))

    assert bool(row['NUM_mask'])


def test_the_index_mask_wins_where_both_tables_have_a_column(tmp_path: Path) -> None:
    """The supplement declares the index's value null, and the index does not."""

    label = write_table(tmp_path, 'vol_index',
                        {'FILE_NAME': ['A.LBL'], 'NUM': ['-999']}, integers=('NUM',))
    supplement = write_table(tmp_path, 'vol_supplemental_index',
                             {'FILE_NAME': ['A.LBL'], 'NUM': ['-999']},
                             integers=('NUM',))
    _declare_null(supplement, 'NUM', '-999')
    row = next(_FileNameKey._index_rows(label, validate=()))

    assert not row['NUM_mask']


def test_a_row_that_is_too_long_raises_at_the_first_row_of_its_chunk(
        tmp_path: Path) -> None:
    """The long row is row 110, but the error comes where its chunk of 100 begins."""

    label = write_table(tmp_path, 'vol_index', {'NUM': [f'{i:03d}' for i in range(150)]})
    table = tmp_path / 'vol_index.tab'
    table.write_bytes(table.read_bytes().replace(b'110\r\n', b'110XY\r\n'))
    rows = Host._index_rows(label, supplement=None)
    for _ in range(100):
        next(rows)

    with pytest.raises(HostIndexError, match='invalid index table .*vol_index.lbl'):
        next(rows)


def test_a_first_row_of_an_empty_table_is_none(tmp_path: Path) -> None:
    label = write_table(tmp_path, 'vol_index', {'NUM': ['1']}, label_rows=0)
    (tmp_path / 'vol_index.tab').write_bytes(b'')
    table = _index_rows.open_table(FCPath(label))

    assert _index_rows.first_row(table, FCPath(label)) is None

##########################################################################################
# The host's claim on the index
##########################################################################################

def test_an_index_of_another_host_is_refused(tmp_path: Path) -> None:
    label = _index(tmp_path, 'A')

    with pytest.raises(WrongHostError, match='not a not_mine index: .*vol_index.lbl'):
        _NotMine._index_rows(label, supplement=None)


def test_a_host_can_claim_the_index_from_its_first_row(tmp_path: Path) -> None:
    label = write_table(tmp_path, 'vol_index', {'NUM': ['1', '2']})

    assert _column(_ByRow._index_rows(label, supplement=None), 'NUM') == ['1', '2']


def test_a_host_can_refuse_the_index_from_its_first_row(tmp_path: Path) -> None:
    label = write_table(tmp_path, 'vol_index', {'NUM': ['2', '1']})

    with pytest.raises(WrongHostError, match='not a by_row index'):
        _ByRow._index_rows(label, supplement=None)


def test_a_given_label_is_used_in_place_of_the_file(tmp_path: Path) -> None:
    """The label file no longer parses, so only the given label can describe the table."""

    label = _index(tmp_path, 'A')
    parsed = Host._parse_pds3(FCPath(label), {})
    label.write_text('ROWS = = 1')

    assert _column(Host._index_rows(label, supplement=None, label=parsed),
                   'VOLUME_ID') == ['V1']

##########################################################################################
# Finding the supplement
##########################################################################################

def test_the_default_supplement_is_the_sibling_file(tmp_path: Path) -> None:
    label = _index(tmp_path, 'AB')
    _supplement(tmp_path, 'AB', VAL=['a', 'b'])

    assert _column(_ByPosition._index_rows(label), 'VAL') == ['a', 'b']


def test_an_uppercase_index_name_gives_an_uppercase_supplement_name() -> None:
    path = Host._supplement_path(FCPath('/data/VOL_INDEX.LBL'))

    assert path.name == 'VOL_SUPPLEMENTAL_INDEX.LBL'


def test_a_name_without_index_gives_no_supplement_name() -> None:
    assert Host._supplement_path(FCPath('/data/catalog.lbl')) is None


def test_a_host_can_name_its_supplement_another_way(tmp_path: Path) -> None:
    class _OwnName(_ByPosition):
        @classmethod
        def _supplement_path(cls, index_path: FCPath) -> FCPath:
            return index_path.with_name('extra.lbl')

    label = _index(tmp_path, 'A')
    _supplement(tmp_path, 'A', stem='extra', VAL=['x'])

    assert _column(_OwnName._index_rows(label), 'VAL') == ['x']


def test_an_explicit_supplement_in_another_directory_is_read(tmp_path: Path) -> None:
    other = tmp_path / 'other'
    other.mkdir()
    label = _index(tmp_path, 'A')
    supplement = _supplement(other, 'A', stem='anything', VAL=['x'])

    assert _column(_ByPosition._index_rows(label, supplement=supplement),
                   'VAL') == ['x']


def test_no_supplement_reads_the_index_alone(tmp_path: Path) -> None:
    label = _index(tmp_path, 'A')
    _supplement(tmp_path, 'A', VAL=['x'])

    assert 'VAL' not in next(_ByPosition._index_rows(label, supplement=None))


def test_a_missing_explicit_supplement_is_not_found(tmp_path: Path) -> None:
    label = _index(tmp_path, 'A')

    with pytest.raises(FileNotFoundError, match='nowhere.lbl'):
        _ByPosition._index_rows(label, supplement=tmp_path / 'nowhere.lbl')


def test_an_empty_supplement_path_is_a_missing_path(tmp_path: Path) -> None:
    label = _index(tmp_path, 'A')

    with pytest.raises(FileNotFoundError):
        _ByPosition._index_rows(label, supplement='')


def test_a_missing_optional_explicit_supplement_is_skipped(tmp_path: Path) -> None:
    label = _index(tmp_path, 'A')
    rows = _ByPosition._index_rows(label, supplement=tmp_path / 'nowhere.lbl',
                                   require_supplement=False)

    assert _column(rows, 'VOLUME_ID') == ['V1']


def test_a_supplement_with_invalid_syntax_is_a_pds_error(tmp_path: Path) -> None:
    label = _index(tmp_path, 'A')
    supplement = _supplement(tmp_path, 'A', VAL=['x'])
    supplement.write_text(supplement.read_text().replace('ROWS = 1',
                                                         'ROWS = 1\nNOTE = "abc'))

    with pytest.raises(PdsHostError, match='cannot parse the PDS3 label .*supplemental'):
        _ByPosition._index_rows(label)


def test_a_label_without_its_table_object_is_an_index_error(tmp_path: Path) -> None:
    label = _index(tmp_path, 'A')
    label.write_text(label.read_text().replace('^INDEX_TABLE', '^TABLE'))

    with pytest.raises(HostIndexError, match='invalid index table .*: the label lacks'):
        _ByPosition._index_rows(label, supplement=None)


def test_a_label_with_an_unreadable_table_is_an_index_error(tmp_path: Path) -> None:
    label = _index(tmp_path, 'A')
    label.write_text(label.read_text().replace('INTERCHANGE_FORMAT = ASCII',
                                               'INTERCHANGE_FORMAT = EBCDIC'))

    with pytest.raises(HostIndexError, match='invalid index table .*vol_index.lbl: '):
        _ByPosition._index_rows(label, supplement=None)

##########################################################################################
# Pairing by position
##########################################################################################

def test_rows_in_the_same_order_pair_by_position(tmp_path: Path) -> None:
    label = _index(tmp_path, 'AB', NUM=['1', '2'])
    _supplement(tmp_path, 'AB', VAL=['a', 'b'])

    assert _column(_ByPosition._index_rows(label), 'VAL') == ['a', 'b']


def test_rows_of_different_files_stop_the_pairing_by_position(tmp_path: Path) -> None:
    label = _index(tmp_path, 'AB')
    _supplement(tmp_path, 'AC', VAL=['a', 'c'])
    rows = _ByPosition._index_rows(label)

    next(rows)
    with pytest.raises(HostIndexError, match="index row 1 gives 'V1/DATA/B.LBL' but"):
        next(rows)


def test_a_different_volume_stops_the_pairing_by_position(tmp_path: Path) -> None:
    label = _index(tmp_path, 'A', volumes=['V1'])
    _supplement(tmp_path, 'A', volumes=['V2'], VAL=['a'])

    with pytest.raises(HostIndexError, match="index row 0 gives 'V1/DATA/A.LBL'"):
        next(_ByPosition._index_rows(label))


def test_a_short_supplement_stops_the_pairing_by_position(tmp_path: Path) -> None:
    label = _index(tmp_path, 'AB')
    _supplement(tmp_path, 'A', VAL=['a'])
    rows = _ByPosition._index_rows(label)

    next(rows)
    with pytest.raises(HostIndexError, match='the supplement ends before index row 1'):
        next(rows)


def test_a_long_supplement_fails_after_the_last_index_row(tmp_path: Path) -> None:
    label = _index(tmp_path, 'A')
    _supplement(tmp_path, 'AB', VAL=['a', 'b'])
    rows = _ByPosition._index_rows(label)

    next(rows)
    with pytest.raises(HostIndexError, match='the supplement has more rows than the'):
        next(rows)


def test_the_index_value_wins_where_both_tables_have_a_column(tmp_path: Path) -> None:
    label = _index(tmp_path, 'A', VAL=['index'])
    _supplement(tmp_path, 'A', VAL=['index-ish'])

    assert _column(_ByPosition._index_rows(label), 'VAL') == ['index']


def test_a_host_can_name_its_own_file_key(tmp_path: Path) -> None:
    label = write_table(tmp_path, 'vol_index', {'FILE_NAME': ['/V1/DATA/A.LBL']})
    write_table(tmp_path, 'vol_supplemental_index', {'FILE_NAME': ['V1/data/a.qub'],
                                                     'VAL': ['x']})

    assert _column(_FileNameKey._index_rows(label), 'VAL') == ['x']

@pytest.mark.parametrize('host', [_ByPosition, _ByFile])
def test_an_index_without_a_file_key_column_fails_at_its_first_row(
        tmp_path: Path, host: type[Host]) -> None:
    label = write_table(tmp_path, 'vol_index', {'VOLUME_ID': ['V1'], 'NUM': ['1']})
    _supplement(tmp_path, 'A', VAL=['a'])

    with pytest.raises(HostIndexError, match='^the index .*vol_index.lbl has no column '
                                             'FILE_SPECIFICATION_NAME, which gives the '
                                             'file of each row$') as excinfo:
        next(host._index_rows(label))
    assert isinstance(excinfo.value.__cause__, KeyError)


@pytest.mark.parametrize('host', [_ByPosition, _ByFile])
def test_a_supplement_without_a_file_key_column_fails_at_its_first_row(
        tmp_path: Path, host: type[Host]) -> None:
    label = _index(tmp_path, 'A')
    write_table(tmp_path, 'vol_supplemental_index', {'VOLUME_ID': ['V1'], 'VAL': ['a']})

    with pytest.raises(HostIndexError, match='^the supplement .*vol_supplemental_index.'
                                             'lbl has no column FILE_SPECIFICATION_NAME, '
                                             'which gives the file of each row$'):
        next(host._index_rows(label))


##########################################################################################
# Pairing by file
##########################################################################################

def test_rows_out_of_order_pair_by_file(tmp_path: Path) -> None:
    label = _index(tmp_path, 'ABC')
    _supplement(tmp_path, 'CAB', VAL=['c', 'a', 'b'])

    assert _column(_ByFile._index_rows(label), 'VAL') == ['a', 'b', 'c']


def test_the_volume_tells_apart_rows_that_give_one_file(tmp_path: Path) -> None:
    label = _index(tmp_path, 'AA', volumes=['V1', 'V2'])
    _supplement(tmp_path, 'AA', volumes=['V2', 'V1'], VAL=['two', 'one'])

    assert _column(_ByFile._index_rows(label), 'VAL') == ['one', 'two']


def test_a_supplement_out_of_order_across_a_chunk_boundary_pairs_by_file(
        tmp_path: Path) -> None:
    """The supplement is in reverse order, so its first row pairs with the last."""

    names = [f'DATA/{i:03d}' for i in range(205)]
    label = write_table(tmp_path, 'vol_index',
                        {'VOLUME_ID': ['V1'] * 205,
                         'FILE_SPECIFICATION_NAME': [f'{name}.LBL' for name in names]})
    write_table(tmp_path, 'vol_supplemental_index',
                {'VOLUME_ID': ['V1'] * 205,
                 'FILE_SPECIFICATION_NAME': [f'{name}.IMG' for name in names[::-1]],
                 'VAL': [name[5:] for name in names[::-1]]})

    assert _column(_ByFile._index_rows(label), 'VAL') == [name[5:] for name in names]


def test_a_file_the_supplement_lacks_fails_at_its_index_row(tmp_path: Path) -> None:
    label = _index(tmp_path, 'AB')
    _supplement(tmp_path, 'A', VAL=['a'])
    rows = _ByFile._index_rows(label)

    next(rows)
    with pytest.raises(HostIndexError, match="does not list the file of index row 1, "
                                             "'V1/DATA/B.LBL'"):
        next(rows)


def test_a_file_the_supplement_repeats_fails_at_the_repeat(tmp_path: Path) -> None:
    label = _index(tmp_path, 'AB')
    _supplement(tmp_path, 'BBA', VAL=['b', 'b', 'a'])

    with pytest.raises(HostIndexError, match="gives 'V1/DATA/B.IMG' a second time, at "
                                             "row 1"):
        next(_ByFile._index_rows(label))


def test_files_the_index_lacks_fail_after_the_last_index_row(tmp_path: Path) -> None:
    label = _index(tmp_path, 'A')
    _supplement(tmp_path, 'BA', VAL=['b', 'a'])
    rows = _ByFile._index_rows(label)

    next(rows)
    with pytest.raises(HostIndexError, match=r"lists files that the index does not, or "
                                             r"lists them more times, such as "
                                             r"\['V1/DATA/B.IMG'\]"):
        next(rows)


def test_unread_supplement_rows_fail_after_the_last_index_row(tmp_path: Path) -> None:
    label = _index(tmp_path, 'A')
    _supplement(tmp_path, 'AB', VAL=['a', 'b'])
    rows = _ByFile._index_rows(label)

    next(rows)
    with pytest.raises(HostIndexError, match=r"such as \['V1/DATA/B.IMG'\]"):
        next(rows)

##########################################################################################
# Checking each pair
##########################################################################################

def test_the_default_check_compares_the_shared_columns(tmp_path: Path) -> None:
    label = _index(tmp_path, 'A', TARGET=['SATURN'])
    _supplement(tmp_path, 'A', TARGET=['TITAN'])

    with pytest.raises(HostIndexError, match="TARGET value mismatch: 'SATURN', 'TITAN'\n"
                                             "index row 0 does not match"):
        next(_ByPosition._index_rows(label))


def test_the_default_check_leaves_out_the_file_key_columns(tmp_path: Path) -> None:
    """The two tables give the same product by its label and by its image file."""

    label = _index(tmp_path, 'A', TARGET=['SATURN'])
    _supplement(tmp_path, 'A', TARGET=['saturn'])

    assert _column(_ByPosition._index_rows(label), 'TARGET') == ['SATURN']


def test_tables_with_no_shared_column_are_refused(tmp_path: Path) -> None:
    label = write_table(tmp_path, 'vol_index', {'FILE_NAME': ['A.LBL']})
    write_table(tmp_path, 'vol_supplemental_index', {'NAME': ['A.LBL']})

    with pytest.raises(HostIndexError, match='index files have no columns in common'):
        _FileNameKey._index_rows(label)


def test_a_check_of_one_named_column(tmp_path: Path) -> None:
    label = _index(tmp_path, 'A', TARGET=['SATURN'], NOTE=['x'])
    _supplement(tmp_path, 'A', TARGET=['SATURN'], NOTE=['y'])

    assert _column(_ByPosition._index_rows(label, validate='TARGET'), 'NOTE') == ['x']


def test_a_check_of_a_list_of_columns(tmp_path: Path) -> None:
    label = _index(tmp_path, 'A', TARGET=['SATURN'], NOTE=['x'])
    _supplement(tmp_path, 'A', TARGET=['SATURN'], NOTE=['y'])

    with pytest.raises(HostIndexError, match="NOTE value mismatch: 'x', 'y'"):
        next(_ByPosition._index_rows(label, validate=['TARGET', 'NOTE']))


def test_a_check_of_numbers_compares_their_values(tmp_path: Path) -> None:
    label = write_table(tmp_path, 'vol_index',
                        {'FILE_NAME': ['A.LBL'], 'NUM': ['1']}, integers=('NUM',))
    write_table(tmp_path, 'vol_supplemental_index',
                {'FILE_NAME': ['A.LBL'], 'NUM': ['2']}, integers=('NUM',))

    with pytest.raises(HostIndexError, match='NUM value mismatch: 1, 2'):
        next(_FileNameKey._index_rows(label))


@pytest.mark.parametrize(('value1', 'value2', 'expected'),
                         [('', 'SATURN', True), ('C1', 'c12', True), ('C1', 'C2', False)],
                         ids=['empty', 'contained', 'different'])
def test_two_strings_are_the_same_if_one_contains_the_other(
        value1: str, value2: str, expected: bool) -> None:
    assert _index_rows.same_value(value1, value2) is expected


@pytest.mark.parametrize(('value1', 'value2', 'expected'),
                         [(np.array([1., 2.]), [1, 2], True),
                          (np.array(['CL1', 'CL2']), np.array(['CL1', 'CL2']), True),
                          (np.array(['CL1', 'CL2']), np.array(['CL1', 'GRN']), False),
                          (np.array([1, 2]), np.array([1, 2, 3]), False)],
                         ids=['numbers', 'texts', 'different', 'other-shape'])
def test_two_arrays_are_the_same_if_their_values_are(value1: Any, value2: Any,
                                                     expected: bool) -> None:
    assert _index_rows.same_value(value1, value2) is expected


@pytest.mark.parametrize(('value1', 'value2', 'expected'),
                         [(np.float64('nan'), float('nan'), True),
                          (np.array([1., np.nan]), np.array([1., np.nan]), True),
                          (np.float64('nan'), 1., False)],
                         ids=['alone', 'in-an-array', 'and-a-number'])
def test_nan_is_the_same_as_nan(value1: Any, value2: Any, expected: bool) -> None:
    assert _index_rows.same_value(value1, value2) is expected


def test_a_column_with_more_than_one_item_is_checked_by_its_values() -> None:
    validator = _index_rows.column_validator(['FILTER_NAME'])

    with pytest.raises(HostIndexError, match='^FILTER_NAME value mismatch: '):
        validator({'FILTER_NAME': np.array(['CL1', 'CL2'])},
                  {'FILTER_NAME': np.array(['CL1', 'GRN'])})


def test_an_empty_check_compares_only_the_files(tmp_path: Path) -> None:
    label = _index(tmp_path, 'A', TARGET=['SATURN'])
    _supplement(tmp_path, 'A', TARGET=['TITAN'])

    assert _column(_ByPosition._index_rows(label, validate=()), 'TARGET') == ['SATURN']


def test_a_check_function_that_returns_false_stops_the_pairing(tmp_path: Path) -> None:
    label = _index(tmp_path, 'A')
    _supplement(tmp_path, 'A')

    with pytest.raises(HostIndexError, match='^index row 0 does not match its '
                                             'supplement row'):
        next(_ByPosition._index_rows(label, validate=lambda index, supp: False))


def test_a_check_function_that_raises_stops_the_pairing(tmp_path: Path) -> None:
    def check(index_row: dict[str, Any], supplement_row: dict[str, Any]) -> bool:
        raise KeyError('NOPE')

    label = _index(tmp_path, 'A')
    _supplement(tmp_path, 'A')

    with pytest.raises(HostIndexError, match="'NOPE'\nindex row 0 does not match"):
        next(_ByPosition._index_rows(label, validate=check))

##########################################################################################
# Filtering
##########################################################################################

@pytest.mark.parametrize(('filter_', 'expected'),
                         [({'NUM': 2}, ['2']),
                          ({'NUM': {1, 3}}, ['1', '3']),
                          ({'NUM': [3]}, ['3']),
                          ({'NUM': (2, 3)}, ['2', '3']),
                          ({'NUM': (1, 2, 3)}, ['1', '2', '3'])],
                         ids=['value', 'set', 'list', 'range', 'long-tuple'])
def test_a_filter_passes_the_rows_it_selects(tmp_path: Path, filter_: dict[str, Any],
                                             expected: list[str]) -> None:
    label = write_table(tmp_path, 'vol_index', {'NUM': ['1', '2', '3']},
                        integers=('NUM',))

    assert _column(Host._index_rows(label, supplement=None, filter=filter_),
                   'NUM') == expected


def test_a_filter_column_that_the_rows_lack_raises_at_the_first_row(
        tmp_path: Path) -> None:
    label = write_table(tmp_path, 'vol_index', {'NUM': ['1']})
    rows = Host._index_rows(label, supplement=None, filter={'OTHER': 1})

    with pytest.raises(KeyError, match='OTHER'):
        next(rows)


def test_given_rows_are_filtered_without_reading_the_tables(tmp_path: Path) -> None:
    rows = iter([{'NUM': 1}, {'NUM': 2}])
    result = _NotMine._index_rows(tmp_path / 'missing.lbl', row_dicts=rows,
                                  filter={'NUM': 2})

    assert list(result) == [{'NUM': 2}]


def test_a_filtered_merged_row_is_tested_on_the_supplement_columns(
        tmp_path: Path) -> None:
    label = _index(tmp_path, 'AB')
    _supplement(tmp_path, 'AB', VAL=['a', 'b'])

    assert _column(_ByFile._index_rows(label, filter={'VAL': 'b'}), 'VAL') == ['b']

##########################################################################################
# Comparing files
##########################################################################################

@pytest.mark.parametrize(('path', 'key'),
                         [('./data/a.lbl', 'DATA/A'),
                          ('/DATA//A.QUB', 'DATA/A'),
                          ('DATA/README', 'DATA/README'),
                          ('', '')],
                         ids=['dot-and-extension', 'slashes', 'no-extension', 'empty'])
def test_a_path_key_ignores_case_slashes_and_extension(path: str, key: str) -> None:
    assert _index_rows.path_key(path) == key


##########################################################################################
# Host.from_index identifies the host and hands over
##########################################################################################

class _Recorder(Host):
    """A host whose from_index records its arguments and yields the NUM of each row."""

    NAME = 'recorder'
    calls: list[dict[str, Any]] = []

    @staticmethod
    def _detect_in_index(label: object) -> bool | None:
        return True

    @classmethod
    def from_index(cls, filepath: Any, **kwargs: Any) -> Iterator[Any]:
        cls.calls.append({'filepath': filepath, **kwargs})
        rows = cls._index_rows(filepath, supplement=kwargs['supplement'],
                               require_supplement=False, label=kwargs['label'],
                               row_dicts=kwargs['row_dicts'],
                               pds3_options=kwargs['pds3_options'],
                               filter=kwargs['filter'])
        return (str(row['NUM']).strip() for row in rows)


class _Other(_Recorder):
    """A second host that claims every index."""

    NAME = 'other'


class _Declines(_Recorder):
    """A host that recognizes no index."""

    NAME = 'declines'

    @staticmethod
    def _detect_in_index(label: object) -> bool | None:
        return False


class _RowOne(_Recorder):
    """A host that recognizes an index only from a first row whose NUM is 1."""

    NAME = 'row_one'

    @staticmethod
    def _detect_in_index(label: object) -> bool | None:
        return None

    @staticmethod
    def _detect_in_row(row_dict: dict[str, Any]) -> bool:
        return bool(str(row_dict['NUM']).strip() == '1')


class _RowAny(_RowOne):
    """A second host that recognizes an index only from its first row."""

    NAME = 'row_any'

    @staticmethod
    def _detect_in_row(row_dict: dict[str, Any]) -> bool:
        return True


class _FailsOnLabel(_Recorder):
    """A host whose detector of index labels reads a keyword that the label lacks."""

    NAME = 'fails_on_label'

    @staticmethod
    def _detect_in_index(label: Any) -> bool | None:
        return bool(label['MISSING_KEYWORD'])


class _FailsOnRow(_RowOne):
    """A host whose detector of rows reads a column that the row lacks."""

    NAME = 'fails_on_row'

    @staticmethod
    def _detect_in_row(row_dict: dict[str, Any]) -> bool:
        return bool(row_dict['MISSING_COLUMN'])


@pytest.fixture
def hosts(monkeypatch: pytest.MonkeyPatch) -> Any:
    """A function that sets the registered hosts and clears the recorded calls."""

    def register(*registered: type[Host]) -> None:
        monkeypatch.setattr(Host, '_HOSTS', list(registered))
        monkeypatch.setattr(_Recorder, 'calls', [])

    return register


@pytest.fixture
def index(tmp_path: Path) -> Path:
    """A three-row index whose NUM column is 1, 2 and 3."""

    return write_table(tmp_path, 'vol_index', {'NUM': ['1', '2', '3']},
                       integers=('NUM',))


def test_from_index_returns_the_hosts_iterator(hosts: Any, index: Path) -> None:
    hosts(_Declines, _Recorder)
    result = Host.from_index(index, filter={'NUM': (2, 3)})

    assert isinstance(result, Iterator)
    assert list(result) == ['2', '3']


def test_every_argument_is_handed_to_the_host_as_given(hosts: Any, index: Path) -> None:
    hosts(_Recorder)
    list(Host.from_index(index, supplement=None, select=1, target='SATURN',
                         timeshift=(1., 'T'), extra='x'))
    call = _Recorder.calls[0]

    assert call.pop('filepath').as_posix() == index.as_posix()
    assert call == {'supplement': None, 'label': None,
                    'row_dicts': None, 'pds3_options': None, 'filter': None,
                    'select': 1, 'target': 'SATURN', 'lightsource': None, 'path': None,
                    'frame': None, 'cadence': None, 'fov': None, 'calibrations': None,
                    'timeshift': (1., 'T'), 'navigation': None, 'tracker': None,
                    'parallel': None, 'extra': 'x'}


def test_a_label_the_caller_gave_is_handed_on(hosts: Any, index: Path) -> None:
    hosts(_Recorder)
    parsed = Host._parse_pds3(index, {})
    list(Host.from_index(index, label=parsed))

    assert _Recorder.calls[0]['label'] is parsed


def test_an_index_that_two_hosts_claim_is_refused(hosts: Any, index: Path) -> None:
    hosts(_Recorder, _Declines, _Other)

    with pytest.raises(HostError, match='index .*vol_index.lbl is claimed by more than '
                                        'one host: recorder, other'):
        Host.from_index(index)


def test_a_detector_of_index_labels_that_raises_is_named_with_the_index(
        hosts: Any, index: Path) -> None:
    hosts(_Recorder, _FailsOnLabel)

    with pytest.raises(HostError, match="^_detect_in_index of host fails_on_label failed "
                                        "on index .*vol_index.lbl: KeyError: "
                                        "'MISSING_KEYWORD'$") as excinfo:
        Host.from_index(index)
    assert isinstance(excinfo.value.__cause__, KeyError)


def test_a_detector_of_rows_that_raises_is_named_with_the_index(
        hosts: Any, index: Path) -> None:
    hosts(_RowOne, _FailsOnRow)

    with pytest.raises(HostError, match="^_detect_in_row of host fails_on_row failed on "
                                        "first row of the index .*vol_index.lbl: "
                                        "KeyError: 'MISSING_COLUMN'$") as excinfo:
        Host.from_index(index)
    assert isinstance(excinfo.value.__cause__, KeyError)


def test_the_first_row_identifies_a_host_the_label_cannot(hosts: Any,
                                                          index: Path) -> None:
    hosts(_Declines, _RowOne)

    assert list(Host.from_index(index)) == ['1', '2', '3']


def test_a_first_row_that_two_hosts_claim_is_refused(hosts: Any, index: Path) -> None:
    hosts(_RowOne, _RowAny)

    with pytest.raises(HostError, match='first row of the index .*vol_index.lbl is '
                                        'claimed by more than one host: row_one, '
                                        'row_any'):
        Host.from_index(index)


def test_an_index_that_no_host_claims_is_unknown(hosts: Any, index: Path) -> None:
    hosts(_Declines)

    with pytest.raises(UnknownHostError, match='unknown host in index .*vol_index.lbl'):
        Host.from_index(index)


def test_a_first_row_that_no_host_claims_is_unknown(hosts: Any, tmp_path: Path) -> None:
    hosts(_RowOne)
    index = write_table(tmp_path, 'vol_index', {'NUM': ['2']}, integers=('NUM',))

    with pytest.raises(UnknownHostError, match='unknown host in index'):
        Host.from_index(index)


def test_an_empty_index_that_only_a_row_could_identify_is_unknown(
        hosts: Any, tmp_path: Path) -> None:
    hosts(_RowAny)
    index = write_table(tmp_path, 'vol_index', {'NUM': ['1']}, label_rows=0)
    (tmp_path / 'vol_index.tab').write_bytes(b'')

    with pytest.raises(UnknownHostError, match='unknown host in index'):
        Host.from_index(index)


@pytest.mark.parametrize('make', [list, iter], ids=['list', 'iterator'])
def test_given_rows_still_hold_the_row_read_to_identify_the_host(
        hosts: Any, index: Path, make: Any) -> None:
    hosts(_RowOne)
    rows = make([{'NUM': 1}, {'NUM': 2}])

    assert list(Host.from_index(index, row_dicts=rows)) == ['1', '2']


def test_no_given_rows_leave_the_host_unknown(hosts: Any, index: Path) -> None:
    hosts(_RowAny)

    with pytest.raises(UnknownHostError, match='unknown host in index'):
        Host.from_index(index, row_dicts=iter([]))

##########################################################################################
