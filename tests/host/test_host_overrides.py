##########################################################################################
# tests/host/test_host_overrides.py: The overrides and the select option of a Host
##########################################################################################

from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from oops         import (Body, Frame, Matrix3, OopsIndexError, OopsTypeError,
                          OopsValueError, Path)
from oops.cadence import SnapCadence, TimeShift
from oops.frame   import Cmatrix, FrameShift, Navigation, TrackerFrame
from oops.host    import Host

DAY = 86400.
TSTART = 0.
TEXP = 100.


@pytest.fixture(scope='module', autouse=True)
def _solar_system() -> Iterator[None]:
    Body.reset_registry()
    Body.define_solar_system('1990-01-01', '2020-01-01')
    yield
    Body.reset_registry()


def _params(target: Any) -> dict[str, Any]:
    """The constructor inputs of an observation from Earth, before any overrides.

    Parameters:
        target: The target of the observation.

    Returns:
        dict[str, Any]: The inputs.
    """

    return {'target': target, 'path': 'EARTH', 'frame': 'IAU_MARS',
            'cadence': SnapCadence(TSTART, TEXP)}


def _tracker_frame(target: Any, tracker: str = 'start') -> TrackerFrame:
    """The frame that the tracker option assigns to an observation of `target`.

    Parameters:
        target: The target of the observation.
        tracker: The tracker option.

    Returns:
        TrackerFrame: The frame of the observation after the overrides.
    """

    params = Host._apply_overrides(_params(target), tracker=tracker)
    frame = params['frame']
    assert isinstance(frame, TrackerFrame)
    return frame


@pytest.mark.parametrize('target', ['NONE', 'none', 'None'])
def test_a_target_of_none_gives_a_tracker_without_a_target(target: str) -> None:
    """A target of "NONE", in any case, gives a TrackerFrame with no target path."""

    frame = _tracker_frame(target)

    assert frame._target_path is None


def test_a_target_of_none_gives_inertial_pointing() -> None:
    """The orientation of the frame at the epoch holds at every later time."""

    frame = _tracker_frame('NONE')
    expected = Frame.as_frame('IAU_MARS').wrt('J2000').transform_at_time(TSTART).matrix

    for t in (TSTART, TSTART + DAY, TSTART + 10. * DAY):
        matrix = frame.transform_at_time(t).matrix
        assert np.abs(matrix.vals - expected.vals).max() < 1.e-15


@pytest.mark.parametrize('target', ['MARS', 'mars'], ids=['upper', 'lower'])
def test_a_target_name_tracks_the_path_of_that_body(target: str) -> None:
    """A body name is converted to the path of that body."""

    frame = _tracker_frame(target)

    assert frame._target_path == Path.as_waypoint('MARS')


def test_a_target_body_tracks_its_path() -> None:
    """A Body is converted to its path."""

    frame = _tracker_frame(Body.lookup('MARS'))

    assert frame._target_path == Path.as_waypoint('MARS')


def test_a_tracked_target_holds_a_fixed_direction() -> None:
    """A tracked target is not inertial: the frame turns to follow it."""

    frame = _tracker_frame('MARS')

    start = frame.transform_at_time(TSTART).matrix.vals
    later = frame.transform_at_time(TSTART + 10. * DAY).matrix.vals
    assert np.abs(later - start).max() > 1.e-6


def test_the_observer_is_the_path_of_the_observation() -> None:
    """The TrackerFrame observes from the path of the observation."""

    frame = _tracker_frame('MARS')

    assert frame._observer_path == Path.as_waypoint('EARTH')


@pytest.mark.parametrize(('tracker', 'epoch'),
                         [('start', TSTART), ('midtime', TSTART + TEXP / 2.),
                          ('end', TSTART + TEXP)])
def test_the_tracker_option_sets_the_epoch(tracker: str, epoch: float) -> None:
    """The epoch is the start, middle or end of the exposure."""

    frame = _tracker_frame('NONE', tracker)

    assert frame._epoch == epoch


def test_an_unknown_tracker_option_is_rejected() -> None:
    """A tracker option other than start, midtime and end is an error."""

    with pytest.raises(ValueError, match='invalid tracker'):
        Host._apply_overrides(_params('NONE'), tracker='finish')


def test_an_unknown_target_name_is_rejected() -> None:
    """A target that names no body cannot be tracked."""

    with pytest.raises(KeyError, match='NOT_A_BODY'):
        Host._apply_overrides(_params('NOT_A_BODY'), tracker='start')


def test_a_tracker_without_a_target_is_rejected() -> None:
    """The host gives no target, and the caller gives none either."""

    params = _params(None)
    del params['target']

    with pytest.raises(OopsValueError, match="^tracker 'start' requires a target, and "
                                             'the observation has none; '):
        Host._apply_overrides(params, tracker='start')


def test_a_target_override_is_tracked() -> None:
    """The target given as an override, not the default target, is the one tracked."""

    params = Host._apply_overrides(_params('MARS'), target='NONE', tracker='start')

    assert params['target'] == 'NONE'
    assert params['frame']._target_path is None


def test_without_the_tracker_option_the_frame_is_unchanged() -> None:
    """No TrackerFrame is assigned unless the tracker option is given."""

    params = Host._apply_overrides(_params('NONE'))

    assert params['frame'] == 'IAU_MARS'


##########################################################################################
# The standard overrides of Host._apply_overrides
##########################################################################################

TURN = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])


def _inertial_params() -> dict[str, Any]:
    """The constructor inputs of an observation from J2000, before any overrides."""

    return {'target': 'NONE', 'path': 'SSB', 'frame': 'J2000',
            'cadence': SnapCadence(0., TEXP)}


def test_a_standard_override_replaces_the_default() -> None:
    params = Host._apply_overrides(_inertial_params(), frame='SOME_FRAME')

    assert params['frame'] == 'SOME_FRAME'


def test_a_timeshift_couples_later_letters_to_the_first() -> None:
    params = Host._apply_overrides(_inertial_params(), timeshift=(5., 'tf'))

    assert isinstance(params['cadence'], TimeShift)
    assert params['cadence'].dt == 5.
    assert isinstance(params['frame'], FrameShift)
    assert params['frame'].dt == 5.
    assert params['frame'].link is params['cadence']


@pytest.mark.parametrize(('letters', 'message'),
                         [('', 'must specify one or more of T/P/F'),
                          ('TX', 'invalid timeshift letters: TX'),
                          ('TT', 'repeated timeshift letters: TT'),
                          ('tFt', 'repeated timeshift letters: TFT')],
                         ids=['empty', 'unknown', 'repeated', 'repeated-apart'])
def test_invalid_timeshift_letters_are_rejected(letters: str, message: str) -> None:
    with pytest.raises(OopsValueError, match=message):
        Host._apply_overrides(_inertial_params(), timeshift=(5., letters))


def test_parallel_and_tracker_cannot_both_be_given() -> None:
    parallel =SimpleNamespace(frame='J2000')

    with pytest.raises(ValueError, match='parallel and tracker cannot both be'):
        Host._apply_overrides(_inertial_params(), parallel=parallel, tracker='start')


def test_a_parallel_observation_fixes_the_frame_relative_to_its_frame() -> None:
    params = _inertial_params()
    params['frame'] = Cmatrix(Matrix3(TURN), 'J2000')
    params = Host._apply_overrides(params, parallel=SimpleNamespace(frame='J2000'))
    frame = params['frame']

    assert isinstance(frame, Cmatrix)
    assert np.abs(frame.transform_at_time(0.).matrix.vals - TURN).max() < 1.e-15


def test_navigation_wraps_the_frame() -> None:
    params = Host._apply_overrides(_inertial_params(), navigation=(0., 0.))

    assert isinstance(params['frame'], Navigation)


##########################################################################################
# The select option of Host._apply_select
##########################################################################################

NAMES = {'ALPHA': 0, 'BETA': 1, 'GAMMA': 2}


class _Obs:
    """A stand-in for an Observation, which _apply_select only stores and returns."""

    def __init__(self, label: str) -> None:
        self.label = label

    def __repr__(self) -> str:
        return f'_Obs({self.label!r})'


@pytest.fixture
def flat() -> tuple[_Obs, ...]:
    """Three observations from one file, as a tuple."""

    return (_Obs('a'), _Obs('b'), _Obs('c'))


@pytest.fixture
def grid() -> np.ndarray[Any, np.dtype[np.object_]]:
    """A 2x2 object array of observations, labeled by row and column."""

    array = np.empty((2, 2), dtype=np.object_)
    for i in range(2):
        for j in range(2):
            array[i, j] = _Obs(f'{i}{j}')
    return array


def test_none_returns_the_observations_themselves(flat: tuple[_Obs, ...]) -> None:
    assert Host._apply_select(flat, None) is flat


@pytest.mark.parametrize(('select', 'index'), [(0, 0), (2, 2), (-1, 2), (np.int64(1), 1)])
def test_an_integer_chooses_one_observation(flat: tuple[_Obs, ...], select: Any,
                                            index: int) -> None:
    assert Host._apply_select(flat, select) is flat[index]


def test_a_slice_of_a_tuple_is_a_tuple(flat: tuple[_Obs, ...]) -> None:
    assert Host._apply_select(flat, slice(1, None)) == flat[1:]


@pytest.mark.parametrize('select', ['beta', 'BETA', 'Beta'])
def test_a_name_ignores_case(flat: tuple[_Obs, ...], select: str) -> None:
    assert Host._apply_select(flat, select, NAMES) is flat[1]


def test_an_integer_out_of_range_is_an_index_error(flat: tuple[_Obs, ...]) -> None:
    with pytest.raises(OopsIndexError, match='select index out of range: 3'):
        Host._apply_select(flat, 3)


def test_an_unknown_name_is_a_value_error(flat: tuple[_Obs, ...]) -> None:
    with pytest.raises(OopsValueError, match="unrecognized select name: 'delta'"):
        Host._apply_select(flat, 'delta', NAMES)


def test_a_name_without_names_is_a_value_error(flat: tuple[_Obs, ...]) -> None:
    with pytest.raises(OopsValueError, match="unrecognized select name: 'beta'"):
        Host._apply_select(flat, 'beta')


@pytest.mark.parametrize('select', [True, 1.5, [0, 1]], ids=['bool', 'float', 'list'])
def test_an_invalid_select_is_a_type_error(flat: tuple[_Obs, ...], select: Any) -> None:
    with pytest.raises(OopsTypeError, match='invalid select'):
        Host._apply_select(flat, select)


def test_a_full_tuple_index_of_an_array_chooses_one_observation(
        grid: np.ndarray[Any, np.dtype[np.object_]]) -> None:
    assert Host._apply_select(grid, (0, 0)) is grid[0, 0]
    assert Host._apply_select(grid, (1, -1)) is grid[1, 1]


def test_a_tuple_with_a_slice_indexes_like_numpy(
        grid: np.ndarray[Any, np.dtype[np.object_]]) -> None:
    column = Host._apply_select(grid, (slice(None), 0))
    assert isinstance(column, np.ndarray)
    assert list(column) == [grid[0, 0], grid[1, 0]]


def test_a_short_tuple_index_of_an_array_chooses_a_row(
        grid: np.ndarray[Any, np.dtype[np.object_]]) -> None:
    row = Host._apply_select(grid, (1,))
    assert isinstance(row, np.ndarray)
    assert list(row) == [grid[1, 0], grid[1, 1]]


def test_a_tuple_index_of_a_tuple_chooses_one_observation(
        flat: tuple[_Obs, ...]) -> None:
    assert Host._apply_select(flat, (2,)) is flat[2]


def test_a_tuple_slice_of_a_tuple_is_a_tuple(flat: tuple[_Obs, ...]) -> None:
    assert Host._apply_select(flat, (slice(None, 2),)) == flat[:2]


def test_a_name_in_a_tuple_stands_for_its_index(
        grid: np.ndarray[Any, np.dtype[np.object_]]) -> None:
    assert Host._apply_select(grid, ('alpha', 'beta'), NAMES) is grid[0, 1]


def test_too_many_tuple_indices_is_an_index_error(
        grid: np.ndarray[Any, np.dtype[np.object_]]) -> None:
    with pytest.raises(OopsIndexError, match=r'invalid select \(0, 0, 0\)'):
        Host._apply_select(grid, (0, 0, 0))


def test_a_tuple_index_out_of_range_is_an_index_error(flat: tuple[_Obs, ...]) -> None:
    with pytest.raises(OopsIndexError, match='index 5 is out of bounds'):
        Host._apply_select(flat, (5,))


def test_an_unknown_name_in_a_tuple_is_a_value_error(
        grid: np.ndarray[Any, np.dtype[np.object_]]) -> None:
    with pytest.raises(OopsValueError, match="unrecognized select name: 'delta'"):
        Host._apply_select(grid, (0, 'delta'), NAMES)


@pytest.mark.parametrize('item', [(0,), True, 1.5], ids=['tuple', 'bool', 'float'])
def test_an_invalid_tuple_item_is_a_type_error(
        grid: np.ndarray[Any, np.dtype[np.object_]], item: Any) -> None:
    with pytest.raises(OopsTypeError, match='invalid select item'):
        Host._apply_select(grid, (0, item))

##########################################################################################
