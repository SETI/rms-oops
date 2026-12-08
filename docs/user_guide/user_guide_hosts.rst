Reading files with the hosts
============================

A *host* reads the data files of one instrument and returns the
:class:`~oops.Observation` objects that describe them. Each host is a class derived from
:class:`~oops.host.Host`, which is also available as ``oops.Host``. The hosts are not
part of ``oops`` itself: each mission's hosts come in a separate package, such as
``rms-host-cassini`` or ``rms-host-galileo``. :meth:`Host.from_file
<oops.host.Host.from_file>` and :meth:`Host.from_index <oops.host.Host.from_index>` find
the host of a file among the hosts you have installed and imported, so a program can read
the files of several instruments without saying which host reads each.

Installing hosts
----------------

Install the package of each mission whose files you read, alongside ``oops``:

.. code-block:: bash

    pip install rms-host-cassini rms-host-galileo

Any number of host packages can be installed together, and a package of hosts written
outside this project is installed and used in the same way. A host package depends on
``oops``, so ``pip`` installs ``oops`` with it when it is not installed already.

How hosts register
------------------

:meth:`Host.from_file <oops.host.Host.from_file>` and :meth:`Host.from_index
<oops.host.Host.from_index>` consider only the hosts that are *registered*. A host
registers itself when its module is imported, so installing a package is not enough:
import it before you read a file. Importing the ``oops`` subpackage of a host package
registers every host in it:

.. code-block:: python

    import host_cassini.oops     # registers Cassini ISS, UVIS, and VIMS
    import host_galileo.oops     # registers Galileo SSI

The top level of a host package also gives the name of each of its host classes, and the
first use of one of those names imports the ``oops`` subpackage and registers its hosts:

.. code-block:: python

    from host_cassini import CassiniISS     # registers the three Cassini hosts

Importing ``host_cassini`` alone does not import ``oops`` and registers nothing, so a
program that only needs a package's other tools does not load ``oops``. A host registers
once; importing its module again has no further effect. A file whose host has not been
registered is reported as a file that no host recognizes.

Reading a file
--------------

:meth:`Host.from_file <oops.host.Host.from_file>` reads one data file, or its detached
PDS3 label, and returns its observation:

.. code-block:: python

    import host_cassini.oops
    from oops import Host

    obs = Host.from_file('/path/to/W1573721822_1.IMG')

The path may be a string, a ``pathlib.Path``, or a ``filecache`` path, so a file in cloud
storage or on a web server works too.

The call asks every registered host whether it recognizes the file, from its PDS3 label,
VICAR header, FITS header, or file name. Exactly one host must claim it. If none does, it
raises :class:`~oops.host.UnknownHostError`. If two or more do, it raises
:class:`~oops.host.HostError`, and the message lists every one of them, so that two
packages that both recognize a file are found out and neither is chosen by the order in
which they were imported. If a host fails with an error while it is asked, the call
raises :class:`~oops.host.HostError`, and the message gives that host and the file.

A PDS3 label is parsed as it is written, with the "strict" method of the parser unless
the ``pds3_options`` argument selects another. Some product labels hold text that the
parser cannot read, and a host may know how to correct the labels of its own instrument.
If a label cannot be parsed as it is written, each registered host that corrects labels
is given the chance to correct it, and a host that can read the corrected label and
recognizes it claims the file. If no correction helps, the parser's first error is
raised: :class:`~oops.host.PdsHostError` for invalid syntax, or
:class:`~oops.OopsValueError` for a value that the parser cannot convert. Either message
gives the path of the label.

The host that claims the file reads it with its own ``from_file`` and is given every
argument as you gave it, so calling the host class directly gives the same result:

.. code-block:: python

    from host_cassini import CassiniISS

    obs = CassiniISS.from_file('/path/to/W1573721822_1.IMG')

Calling the host class directly reads a file of that host only; a file of another
instrument raises :class:`~oops.host.WrongHostError`.

Most hosts return one observation for a file. A file that holds several returns them as
a tuple or a NumPy array, and the ``select`` argument picks one or more of them by
position or by the name that the host gives them. ``astrometry=True`` reads the timing
and geometry of an observation without its data array.

Every host accepts the same arguments that replace what it would build:

- ``target``, ``lightsource``, ``path``, ``frame``, ``cadence``, and ``fov`` replace the
  host's value when they are given. A ``frame`` such as a :class:`~oops.frame.Cmatrix`
  is used as it is given.
- ``calibrations`` replaces the calibrations that the host attaches; an empty list
  removes them, and the default None keeps them.
- ``timeshift`` gives the observation a time shift that can be fitted, ``navigation``
  wraps its frame in one whose pointing can be fitted, and ``tracker`` and ``parallel``
  tie its frame to a target body or to another observation.

The API reference of :meth:`Host.from_file <oops.host.Host.from_file>` describes each
argument in full. A host may accept further arguments of its own, which its package
documents. Extra keywords are passed on to the host, and a host raises :class:`TypeError`
for a keyword it does not take. :meth:`Host.from_index <oops.host.Host.from_index>`
passes keywords on in the same way.

.. _user_guide_hosts_index:

Reading an index
----------------

:meth:`Host.from_index <oops.host.Host.from_index>` reads a PDS3 index table and returns
an iterator over its observations, one for each row, in index order. A program that needs
``len()`` or indexing wraps the call in ``list()``:

.. code-block:: python

    observations = list(Host.from_index('/path/to/COISS_2001_index.lbl'))

The call parses the index label as it is written and asks every registered host whether
it recognizes it. A host that cannot tell from the label alone says so, and if no host
claims the label, the first row of the index is read, and only that row, and offered to
each of those hosts. As for a file, exactly one host must claim the index.

The rows are read 100 at a time as the iteration proceeds, and each row's observation is
built when the iteration reaches that row, so an index of any size is read while only a
few rows are held in memory. An error in a row is raised when the iteration reaches that
row, and the iteration ends there. The one exception is the first row when no host claims
the label: the call reads that row itself, so an error in reading it is raised when the
call is made.

Many indexes have a supplemental index: a second table with more columns for the same
products, whose columns are merged into each row. The ``supplement`` argument selects it.
By default, it is the file beside the index that the host chooses, which for most hosts is
the file whose name matches the index's except that "_index" is replaced by
"_supplemental_index", in either case. ``supplement=None`` reads the index alone, and an
explicit path is read from its own directory. A host whose observations need
the supplement's columns raises :class:`~oops.host.HostIndexError` for
``supplement=None``. Where the index and its supplement both have a column, the row has
the index's value.

The ``filter`` argument selects rows by their column values. It is a dictionary of column
names, each with a value that the column must equal, a set, list, or tuple of values that
it must be one of, or a tuple of two values that bound a range, bounds included:

.. code-block:: python

    rows = Host.from_index(index_path,
                           filter={'TARGET_NAME': {'TITAN', 'RHEA'},
                                   'EXPOSURE_DURATION': (0.5, 10.0)})

A tuple of two values is always a range; give two single values as a set or a list. A
row that lacks a column that the filter tests raises :class:`KeyError`. The
``row_dicts`` argument gives rows that you have read already, one dictionary per row with
the columns of the supplement merged in, and the tables are then not read.

These errors are raised when the call is made:

- :class:`~oops.host.UnknownHostError` for an index that no registered host claims, and
  :class:`~oops.host.HostError` for one that two or more claim, or for a host that fails
  with an error while it is asked about the index.
- :class:`~oops.host.PdsHostError` for a label that cannot be parsed, and
  :class:`FileNotFoundError` for a missing label.
- :class:`~oops.host.HostIndexError` for a label that does not describe a readable table,
  or a required supplement whose name the index's name does not give.
- When no host claims the index label, the call reads the first row of the index before it
  returns, so these errors from that row are also raised when the call is made:
  :class:`FileNotFoundError` for a missing index table file, and
  :class:`~oops.host.HostIndexError` for a first row that cannot be read. Given
  ``row_dicts``, the call takes the first row from it instead, and an error raised in
  giving that row is raised when the call is made. The supplement is read only as the
  iteration proceeds.

These are raised as the iteration reaches the row concerned:

- :class:`FileNotFoundError` when the iteration starts, if a table file does not exist and
  the call did not already read it for the first row.
- :class:`~oops.host.HostIndexError` for a table file that holds fewer rows than its label
  says, after every row it holds, or more, after the last row.
- :class:`~oops.host.HostIndexError` for a row that is longer than the label says. The
  rows are read 100 at a time, so this error is raised at the first row of the 100 that
  hold it, and up to 99 earlier rows are never returned.
- :class:`~oops.host.HostIndexError` for an index row and a supplement row that give
  different files or do not match, an index row for which the supplement has no row,
  and, after the last index row, supplement rows that were not paired with any index row.
  The first row of an index or a supplement that lacks a column that gives the file of
  its rows raises the same error, and the message gives the column and the table.
- :class:`KeyError` for a row that lacks a column that ``filter`` tests.
- Any error that the host raises as it builds an observation from a row.

.. _user_guide_hosts_files:

The files of an observation
---------------------------

Each host gives an observation subfields that name its files. For an observation read
from a file, they are:

``filepath``
    The path of the image file, as a ``filecache`` path, whichever file you passed.
``basename``
    The name of the image file.
``image_url``
    The absolute path or URL of the image file.
``image_abspath``
    The path of the image file on the local disk, if the host read the image file. An
    observation read from a detached label alone, with ``astrometry=True``, has none,
    because its image file was never read.
``label_url`` and ``label_abspath``
    The absolute path or URL of the detached PDS3 label and its path on the local disk,
    when the host read a detached label. An observation read from the image file alone
    has neither.

An observation built from a row of an index has only ``filepath`` and ``basename``.
``filepath`` is the relative path of the file as the index gives it, a string such as the
volume and the file specification name joined with "/", and ``basename`` is its last
component. To find the file, join that path with the root directory of your copy of the
volumes. Reading an index never retrieves a data file.

Missing values
--------------

A PDS3 label or a VICAR header may give a text such as "UNK" or "N/A" where a value is
missing. Every host leaves such an item out of what it reports, rather than reporting the
text as a value. The texts are listed in :data:`~oops.host.PDS3_NULL_TEXTS`: "UNK",
"N/A", "NULL", "UNKNOWN", "NOT APPLICABLE", "---", and the empty string, matched without
regard to case or to blanks at either end. :func:`~oops.host.is_pds3_null` tells whether
a value is one of them. Numeric fill values, such as -999, differ from one data set to
another, and each host's documentation says how it treats them.
