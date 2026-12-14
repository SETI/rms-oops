##########################################################################################
# tests/host/test_host_from_file.py: Host.from_file and the reading of a file
##########################################################################################

import gc
import re
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from astropy.io import fits
from filecache  import FCPath
from vicar      import VicarImage, VicarLabel

from oops             import OopsValueError
from oops.cadence     import SnapCadence
from oops.fov         import FlatFOV
from oops.host        import (PDS3_NULL_TEXTS, Host, HostError, PdsHostError,
                              WrongHostError, host_, is_pds3_null)
from oops.observation import Snapshot
from tests.host._tables import write_table

LABEL = 'PDS_VERSION_ID = PDS3\nINSTRUMENT_ID = CAM_A\n^IMAGE = "image.img"\nEND\n'
PROSE = 'a line of prose\n'
BROKEN_LABEL = LABEL.replace('END\n', PROSE + 'END\n')
BAD_DAY = '2003-02-30T00:00:00'
BAD_DAY_LABEL = LABEL.replace('END\n', f'START_TIME = {BAD_DAY}\nEND\n')

RECEIVED: list[tuple[Any, dict[str, Any]]] = []


class _CamA(Host):
    """A host that claims the label of CAM_A and records what its from_file receives."""

    NAME = 'cam_a'

    @staticmethod
    def _detect_in_pds3(label: Any) -> bool:
        return bool(label.get('INSTRUMENT_ID') == 'CAM_A')

    @classmethod
    def from_file(cls, fileinfo: Any, **kwargs: Any) -> Any:
        RECEIVED.append((fileinfo, kwargs))
        return cls._read_fileinfo(fileinfo, formats='PVFO',
                                  pds3_options=kwargs['pds3_options'])


class _Corrects(_CamA):
    """A host of CAM_A whose correction removes the line of prose."""

    NAME = 'corrects'

    @classmethod
    def _correct_label_text(cls, text: str, filepath: FCPath) -> str:
        return text.replace(PROSE, '')


class _CorrectsDay(_CamA):
    """A host of CAM_A whose correction replaces an impossible date."""

    NAME = 'corrects_day'

    @classmethod
    def _correct_label_text(cls, text: str, filepath: FCPath) -> str:
        return text.replace(BAD_DAY, '2003-03-02T00:00:00')


class _AlsoCorrects(_Corrects):
    """A second host of CAM_A whose correction removes the line of prose."""

    NAME = 'also_corrects'


class _CorrectsOther(_Corrects):
    """A host whose correction removes the prose but which claims only CAM_B."""

    NAME = 'corrects_other'

    @staticmethod
    def _detect_in_pds3(label: Any) -> bool:
        return bool(label.get('INSTRUMENT_ID') == 'CAM_B')


class _CorrectsBadly(_CamA):
    """A host whose correction fails on a label without the line it looks for."""

    NAME = 'corrects_badly'

    @classmethod
    def _correct_label_text(cls, text: str, filepath: FCPath) -> str:
        lines = [line for line in text.split('\n') if line.startswith('MISSING')]
        return lines[0]


class _CorrectsNothing(_CamA):
    """A host whose correction changes nothing."""

    NAME = 'corrects_nothing'

    @classmethod
    def _correct_label_text(cls, text: str, filepath: FCPath) -> str:
        return text


class _ClaimsAll(Host):
    """A host that claims every file of every format."""

    NAME = 'claims_all'

    @staticmethod
    def _detect_in_pds3(label: Any) -> bool:
        return True

    @staticmethod
    def _detect_in_vicar(label: Any) -> bool:
        return True

    @staticmethod
    def _detect_in_fits(hdulist: Any) -> bool:
        return True

    @staticmethod
    def _detect_in_file(filepath: Any) -> bool:
        return True

    @classmethod
    def from_file(cls, fileinfo: Any, **kwargs: Any) -> Any:
        RECEIVED.append((fileinfo, kwargs))
        return None


class _AlsoClaimsAll(_ClaimsAll):
    """A second host that claims every file of every format."""

    NAME = 'also_claims_all'


def _starts_with_name(value: Any) -> bool:
    """A test that calls a string method on a value of any type."""

    return bool(value.startswith('NAME'))


class _FailsToDetect(Host):
    """A host whose every detector calls a string method on a set of names."""

    NAME = 'fails_to_detect'

    @staticmethod
    def _detect_in_pds3(label: Any) -> bool:
        return _starts_with_name({'AAA', 'BBB'})

    @staticmethod
    def _detect_in_vicar(label: Any) -> bool:
        return _starts_with_name({'AAA', 'BBB'})

    @staticmethod
    def _detect_in_fits(hdulist: Any) -> bool:
        return _starts_with_name({'AAA', 'BBB'})

    @staticmethod
    def _detect_in_file(filepath: Any) -> bool:
        return _starts_with_name({'AAA', 'BBB'})


class _Calibrating(Host):
    """A host that claims the label of CAM_A and attaches a calibration by default."""

    NAME = 'calibrating'
    CALIBRATION = ['attached']

    @staticmethod
    def _detect_in_pds3(label: Any) -> bool:
        return True

    @classmethod
    def from_file(cls, fileinfo: Any, *, calibrations: Any = None,
                  **kwargs: Any) -> Any:
        RECEIVED.append((fileinfo, {'calibrations': calibrations}))
        return cls.CALIBRATION if calibrations is None else calibrations


@pytest.fixture
def hosts(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """A function that sets the registered hosts and clears what they received."""

    def register(*registered: type[Host]) -> None:
        monkeypatch.setattr(Host, '_HOSTS', list(registered))
        RECEIVED.clear()

    return register


def _write(directory: Path, name: str, text: str) -> Path:
    filepath = directory / name
    filepath.write_text(text)
    return filepath


def _write_label(directory: Path) -> Path:
    return _write(directory, 'image.lbl', LABEL)


def _write_fits(directory: Path) -> Path:
    filepath = directory / 'image.fits'
    fits.PrimaryHDU(np.zeros((2, 2), dtype=np.uint8)).writeto(filepath)
    return filepath


def _write_vicar(directory: Path) -> Path:
    filepath = directory / 'image.vic'
    VicarImage.from_array(np.zeros((2, 2), dtype=np.uint8)).write_file(filepath)
    return filepath


def _write_other(directory: Path) -> Path:
    return _write(directory, 'image.dat', '\x00' * 16)

##########################################################################################
# What the host receives
##########################################################################################

def test_a_detached_label_is_passed_to_the_host_as_its_path(
        tmp_path: Path, hosts: Callable[..., None]) -> None:
    hosts(_CamA)
    filepath = _write_label(tmp_path)
    Host.from_file(filepath)

    assert RECEIVED[0][0] is filepath


def test_an_attached_label_is_passed_to_the_host_as_its_path(
        tmp_path: Path, hosts: Callable[..., None]) -> None:
    hosts(_CamA)
    filepath = _write(tmp_path, 'image.img', LABEL)
    Host.from_file(filepath)

    assert RECEIVED[0][0] is filepath


def test_the_host_receives_the_pds3_options_as_the_caller_gave_them(
        tmp_path: Path, hosts: Callable[..., None]) -> None:
    hosts(_CamA)
    Host.from_file(_write_label(tmp_path))

    assert RECEIVED[0][1]['pds3_options'] is None


def test_every_other_argument_is_handed_to_the_host_as_given(
        tmp_path: Path, hosts: Callable[..., None]) -> None:
    hosts(_CamA)
    Host.from_file(_write_label(tmp_path), select=0, target='SATURN', extra='x')
    kwargs = RECEIVED[0][1]

    assert kwargs == {'pds3_options': None, 'select': 0, 'astrometry': False,
                      'target': 'SATURN', 'lightsource': None, 'path': None,
                      'frame': None, 'cadence': None, 'fov': None, 'calibrations': None,
                      'timeshift': None, 'navigation': None, 'tracker': None,
                      'parallel': None, 'extra': 'x'}


def test_a_vicar_file_is_passed_to_the_host_as_its_content(
        tmp_path: Path, hosts: Callable[..., None]) -> None:
    hosts(_ClaimsAll)
    Host.from_file(_write_vicar(tmp_path), astrometry=True)

    assert isinstance(RECEIVED[0][0], VicarLabel)


def test_a_fits_file_is_passed_to_the_host_as_the_callers_path(
        tmp_path: Path, hosts: Callable[..., None]) -> None:
    hosts(_ClaimsAll)
    filepath = _write_fits(tmp_path)
    Host.from_file(filepath)

    assert RECEIVED[0][0] == filepath


def test_a_fits_file_is_closed_when_the_host_is_handed_the_path(
        tmp_path: Path, hosts: Callable[..., None]) -> None:
    hosts(_ClaimsAll)
    filepath = _write_fits(tmp_path)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        Host.from_file(filepath)
        gc.collect()

    assert [w for w in caught if 'image.fits' in str(w.message)] == []


def test_a_fits_file_is_closed_when_no_host_claims_it(
        tmp_path: Path, hosts: Callable[..., None]) -> None:
    hosts(_CamA)
    filepath = _write_fits(tmp_path)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with pytest.raises(WrongHostError, match='image.fits'):
            Host.from_file(filepath)
        gc.collect()

    assert [w for w in caught if 'image.fits' in str(w.message)] == []


def test_the_dispatcher_keeps_the_calibration_a_host_attaches(
        tmp_path: Path, hosts: Callable[..., None]) -> None:
    hosts(_Calibrating)
    filepath = _write_label(tmp_path)

    assert _Calibrating.from_file(filepath) == _Calibrating.CALIBRATION
    assert Host.from_file(filepath) == _Calibrating.CALIBRATION


def test_an_empty_calibration_list_removes_the_calibration_a_host_attaches(
        tmp_path: Path, hosts: Callable[..., None]) -> None:
    hosts(_Calibrating)

    assert Host.from_file(_write_label(tmp_path), calibrations=[]) == []


def test_a_file_of_another_format_is_passed_to_the_host_as_its_path(
        tmp_path: Path, hosts: Callable[..., None]) -> None:
    hosts(_ClaimsAll)
    filepath = _write_other(tmp_path)
    Host.from_file(filepath)

    assert RECEIVED[0][0].as_posix() == filepath.as_posix()


def test_content_already_parsed_is_returned_as_it_is(tmp_path: Path) -> None:
    label = Host._parse_pds3(FCPath(_write_label(tmp_path)), {})

    assert _CamA._read_fileinfo(label, formats='P') is label


def test_the_default_correction_returns_the_text_unchanged() -> None:
    assert Host._correct_label_text(LABEL, FCPath('image.lbl')) is LABEL

##########################################################################################
# More than one claimant
##########################################################################################

@pytest.mark.parametrize(('writer', 'kind'),
                         [(_write_label, 'PDS3 label'), (_write_fits, 'FITS file'),
                          (_write_vicar, 'VICAR file'), (_write_other, 'file')],
                         ids=['pds3', 'fits', 'vicar', 'other'])
def test_a_file_that_two_hosts_claim_is_refused(
        tmp_path: Path, hosts: Callable[..., None], writer: Callable[[Path], Path],
        kind: str) -> None:
    hosts(_ClaimsAll, _AlsoClaimsAll)
    filepath = writer(tmp_path)

    with pytest.raises(HostError, match=f'{kind} .*{filepath.name} is claimed by more '
                                        f'than one host: claims_all, also_claims_all'):
        Host.from_file(filepath)

##########################################################################################
# A detector that raises
##########################################################################################

@pytest.mark.parametrize(('writer', 'detector', 'kind'),
                         [(_write_label, '_detect_in_pds3', 'PDS3 label'),
                          (_write_fits, '_detect_in_fits', 'FITS file'),
                          (_write_vicar, '_detect_in_vicar', 'VICAR file'),
                          (_write_other, '_detect_in_file', 'file')],
                         ids=['pds3', 'fits', 'vicar', 'other'])
def test_a_detector_that_raises_is_named_with_the_file(
        tmp_path: Path, hosts: Callable[..., None], writer: Callable[[Path], Path],
        detector: str, kind: str) -> None:
    """The file is one that another host claims."""

    hosts(_ClaimsAll, _FailsToDetect)
    filepath = writer(tmp_path)

    with pytest.raises(HostError, match=f'^{detector} of host fails_to_detect failed on '
                                        f'{kind} .*{filepath.name}: AttributeError: '
                                        "'set' object has no attribute 'startswith'$"
                       ) as excinfo:
        Host.from_file(filepath)
    assert isinstance(excinfo.value.__cause__, AttributeError)

##########################################################################################
# Corrections of label text when a label cannot be parsed
##########################################################################################

def test_a_host_whose_correction_reads_the_label_claims_it(
        tmp_path: Path, hosts: Callable[..., None]) -> None:
    hosts(_CamA, _CorrectsOther, _Corrects)
    filepath = _write(tmp_path, 'image.lbl', BROKEN_LABEL)
    label = Host.from_file(filepath)

    assert label['INSTRUMENT_ID'] == 'CAM_A'


def test_a_corrected_label_keeps_the_path_of_its_file(
        tmp_path: Path, hosts: Callable[..., None]) -> None:
    hosts(_Corrects)
    filepath = _write(tmp_path, 'image.lbl', BROKEN_LABEL)
    label = Host.from_file(filepath)

    assert label.filepath.as_posix() == filepath.as_posix()


def test_a_label_with_an_impossible_date_is_read_by_a_correction(
        tmp_path: Path, hosts: Callable[..., None]) -> None:
    hosts(_CorrectsDay)
    filepath = _write(tmp_path, 'image.lbl', BAD_DAY_LABEL)
    label = Host.from_file(filepath)

    assert label['START_TIME'].isoformat() == '2003-03-02T00:00:00'


def test_a_label_with_an_impossible_date_that_no_correction_reads_is_refused(
        tmp_path: Path, hosts: Callable[..., None]) -> None:
    hosts(_CamA, _CorrectsNothing)
    filepath = _write(tmp_path, 'image.lbl', BAD_DAY_LABEL)

    # The message comes from datetime, which words it differently in each Python version
    with pytest.raises(OopsValueError, match=f'^cannot read the PDS3 label '
                                             f'{re.escape(str(filepath))}: .*day .*month'):
        Host.from_file(filepath)


def test_a_label_that_two_corrections_read_is_refused(
        tmp_path: Path, hosts: Callable[..., None]) -> None:
    hosts(_Corrects, _CamA, _AlsoCorrects)
    filepath = _write(tmp_path, 'image.lbl', BROKEN_LABEL)

    with pytest.raises(HostError, match='PDS3 label .*image.lbl is claimed by more than '
                                        'one host: corrects, also_corrects'):
        Host.from_file(filepath)


def test_a_correction_that_raises_is_named_with_the_file(
        tmp_path: Path, hosts: Callable[..., None]) -> None:
    """The label is one that another host's correction reads."""

    hosts(_Corrects, _CorrectsBadly)
    filepath = _write(tmp_path, 'image.lbl', BROKEN_LABEL)

    with pytest.raises(HostError, match='^_correct_label_text of host corrects_badly '
                                        'failed on PDS3 label .*image.lbl: IndexError: '
                                        'list index out of range$') as excinfo:
        Host.from_file(filepath)
    assert isinstance(excinfo.value.__cause__, IndexError)


def test_a_label_that_no_correction_reads_raises_the_parse_error(
        tmp_path: Path, hosts: Callable[..., None]) -> None:
    hosts(_CamA, _CorrectsNothing, _CorrectsOther)
    filepath = _write(tmp_path, 'image.lbl', BROKEN_LABEL)

    with pytest.raises(PdsHostError, match='cannot parse the PDS3 label .*image.lbl: '
                                           "Expected 'END', found 'a'"):
        Host.from_file(filepath)


def test_a_host_parses_its_own_label_with_its_correction(tmp_path: Path) -> None:
    filepath = _write(tmp_path, 'image.lbl', BROKEN_LABEL)
    label = _Corrects._read_fileinfo(filepath, formats='P')

    assert label['INSTRUMENT_ID'] == 'CAM_A'


def test_a_label_that_the_hosts_own_correction_cannot_read_is_refused(
        tmp_path: Path) -> None:
    filepath = _write(tmp_path, 'image.lbl', BROKEN_LABEL)

    with pytest.raises(PdsHostError, match='cannot parse the PDS3 label .*image.lbl'):
        _CorrectsNothing._read_fileinfo(filepath, formats='P')


def test_a_correction_that_raises_in_the_hosts_own_read_is_named_with_the_file(
        tmp_path: Path) -> None:
    filepath = _write(tmp_path, 'image.lbl', BROKEN_LABEL)

    with pytest.raises(HostError, match='^_correct_label_text of host corrects_badly '
                                        'failed on PDS3 label .*image.lbl: IndexError: '
                                        'list index out of range$') as excinfo:
        _CorrectsBadly._read_fileinfo(filepath, formats='P')
    assert isinstance(excinfo.value.__cause__, IndexError)


def test_an_invalid_option_is_refused_with_a_correction(tmp_path: Path) -> None:
    filepath = _write(tmp_path, 'image.lbl', BROKEN_LABEL)

    with pytest.raises(OopsValueError, match='^cannot read the PDS3 label .*image.lbl: '):
        _Corrects._read_fileinfo(filepath, formats='P', pds3_options={'fmt_dirs': None})


def test_an_index_label_is_parsed_as_it_is_written(tmp_path: Path) -> None:
    """The correction would break the label, so the index is read only if it is unused."""

    class _BreaksLabels(Host):
        NAME = 'breaks_labels'

        @staticmethod
        def _detect_in_index(label: object) -> bool:
            return True

        @classmethod
        def _correct_label_text(cls, text: str, filepath: FCPath) -> str:
            return 'not a label'

    label = write_table(tmp_path, 'vol_index', {'NUM': ['1']})

    assert [str(row['NUM']) for row in
            _BreaksLabels._index_rows(label, supplement=None)] == ['1']

##########################################################################################
# Reading the text of a label for a correction
##########################################################################################

def _upper(text: str, filepath: FCPath) -> str:
    return text.upper()


def test_the_text_of_an_attached_label_without_end_cannot_be_read(
        tmp_path: Path) -> None:
    filepath = _write(tmp_path, 'image.img', 'PDS_VERSION_ID = PDS3\n')

    with pytest.raises(PdsHostError, match='cannot parse the PDS3 label .*image.img: '
                                           'missing END statement'):
        Host._parse_pds3(FCPath(filepath), {}, correct=_upper)


def test_a_compound_label_is_read_as_its_whole_text(tmp_path: Path) -> None:
    filepath = FCPath(_write(tmp_path, 'image.lbl', LABEL + 'trailing text\n'))
    (text, _) = Host._pds3_source(filepath, {'method': 'compound'}, _upper)

    assert text.endswith('TRAILING TEXT\n')


def test_a_vax_label_is_read_with_the_vax_reader(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(host_, 'read_vax_binary_label', lambda filepath: 'vax text\n')
    (text, options) = Host._pds3_source(FCPath(tmp_path / 'image.lbl'), {'vax': True},
                                        _upper)

    assert (text, options) == ('VAX TEXT\n', {'fmt_dirs': [FCPath(tmp_path)]})


def test_a_corrected_label_finds_the_format_file_beside_it(tmp_path: Path) -> None:
    text = ('PDS_VERSION_ID = PDS3\nOBJECT = TABLE\n  ^STRUCTURE = "COLUMNS.FMT"\n'
            'END_OBJECT = TABLE\nEND\n')
    _write(tmp_path, 'COLUMNS.FMT', 'OBJECT = COLUMN\n  NAME = FIRST\n'
                                    'END_OBJECT = COLUMN\nEND\n')
    filepath = FCPath(_write(tmp_path, 'image.lbl', text))
    label = Host._parse_pds3(filepath, {'expand': True}, correct=_upper)

    assert label['TABLE']['FIRST']['NAME'] == 'FIRST'


def test_corrected_text_of_one_line_is_still_read_as_text(tmp_path: Path) -> None:
    filepath = FCPath(_write_label(tmp_path))
    (text, _) = Host._pds3_source(filepath, {}, lambda text, path: 'END')

    assert text == 'END\n'


def test_an_invalid_parser_option_is_a_value_error(tmp_path: Path) -> None:
    filepath = FCPath(_write_label(tmp_path))

    with pytest.raises(OopsValueError, match='invalid method'):
        Host._parse_pds3(filepath, {'method': 'bogus'})


##########################################################################################
# Host._set_path_attributes names the files
##########################################################################################

def _snapshot(*, data: bool, header: bool = False) -> Snapshot:
    """A minimal observation, with a data array if `data` is True and a header_dict if
    `header` is True."""

    subfields: dict[str, object] = {'data': np.zeros((2, 2))} if data else {}
    if header:
        subfields['header_dict'] = {}
    return Snapshot(('v', 'u'), cadence=SnapCadence(0., 1.),
                    fov=FlatFOV((1.e-3, 1.e-3), (2, 2)), path='SSB', frame='J2000',
                    **subfields)


@pytest.fixture
def image(tmp_path: Path) -> Path:
    filepath = tmp_path / 'data' / 'IMAGE.IMG'
    filepath.parent.mkdir()
    filepath.write_bytes(b'')
    return filepath


@pytest.fixture
def label(tmp_path: Path) -> Path:
    filepath = tmp_path / 'data' / 'IMAGE.LBL'
    filepath.parent.mkdir(exist_ok=True)
    filepath.write_text('END\n')
    return filepath

##########################################################################################
# An image file passed alone
##########################################################################################

def test_an_image_alone_gives_its_path_name_url_and_local_path_and_no_label(
        image: Path) -> None:
    obs = _snapshot(data=False)
    Host._set_path_attributes(obs, image, None)
    expected = {'filepath': FCPath(image), 'basename': 'IMAGE.IMG',
                'image_url': image.as_posix(), 'image_abspath': image.resolve()}

    assert obs.subfields == expected

##########################################################################################
# A label passed
##########################################################################################

def test_a_label_gives_the_image_and_label_subfields(image: Path, label: Path) -> None:
    obs = _snapshot(data=True)
    Host._set_path_attributes(obs, image, label)
    expected = {'filepath': FCPath(image), 'basename': 'IMAGE.IMG',
                'image_url': image.as_posix(), 'image_abspath': image.resolve(),
                'label_url': label.as_posix(), 'label_abspath': label.resolve()}

    assert {key: obs.subfields[key] for key in expected} == expected


def test_a_label_without_the_image_array_gives_the_image_url_but_no_image_abspath(
        image: Path, label: Path) -> None:
    """For astrometry, the host reads the label and leaves the image file unread."""

    obs = _snapshot(data=False)
    Host._set_path_attributes(obs, image, label)
    expected = {'filepath': FCPath(image), 'basename': 'IMAGE.IMG',
                'image_url': image.as_posix(), 'label_url': label.as_posix(),
                'label_abspath': label.resolve()}

    assert obs.subfields == expected


def test_the_local_paths_create_no_directory(tmp_path: Path) -> None:
    """Neither file exists, as for a remote file that was never retrieved."""

    image = tmp_path / 'image_dir' / 'IMAGE.IMG'
    label = tmp_path / 'label_dir' / 'IMAGE.LBL'
    Host._set_path_attributes(_snapshot(data=True), image, label)

    assert not image.parent.exists()
    assert not label.parent.exists()


def test_a_label_with_the_header_of_the_image_file_gives_image_abspath(
        image: Path, label: Path) -> None:
    obs = _snapshot(data=False, header=True)
    Host._set_path_attributes(obs, image, label)

    assert obs.image_abspath == image.resolve()

##########################################################################################
# An index row
##########################################################################################

def test_an_index_row_gives_only_its_relative_path_and_name() -> None:
    obs = _snapshot(data=False)
    Host._set_path_attributes(obs, 'COISS_2001/data/1/N1_1.IMG', None)

    assert obs.subfields == {'filepath': 'COISS_2001/data/1/N1_1.IMG',
                             'basename': 'N1_1.IMG'}


##########################################################################################
# is_pds3_null and PDS3_NULL_TEXTS
##########################################################################################

def test_the_null_texts_are_the_seven_placeholders() -> None:
    assert PDS3_NULL_TEXTS == {'UNK', 'N/A', 'NULL', 'UNKNOWN', 'NOT APPLICABLE', '---',
                               ''}


@pytest.mark.parametrize('value', ['UNK', 'n/a', '  Null ', 'unknown', 'Not Applicable',
                                   '---', '', '   '])
def test_a_null_text_in_any_case_and_padding_is_null(value: str) -> None:
    assert is_pds3_null(value)


@pytest.mark.parametrize('value', ['UNKX', 'NOT UNK', 'N / A', '--', 'NONE'],
                         ids=['longer', 'contains', 'inner-blanks', 'shorter', 'none'])
def test_a_text_that_is_not_a_whole_null_text_is_not_null(value: str) -> None:
    assert not is_pds3_null(value)


@pytest.mark.parametrize('value', [None, 0, -999, ['UNK'], ('UNK',)],
                         ids=['none', 'zero', 'fill', 'list', 'tuple'])
def test_a_value_that_is_not_a_string_is_not_null(value: Any) -> None:
    assert not is_pds3_null(value)

##########################################################################################
