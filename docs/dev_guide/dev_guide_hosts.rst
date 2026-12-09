Writing a host
==============

A host reads the data files of one instrument and returns the observations that describe
them. The :doc:`User's Guide chapter on hosts </user_guide/user_guide_hosts>` describes
what a caller sees: how hosts are installed and registered, what
:meth:`Host.from_file <oops.host.Host.from_file>` and :meth:`Host.from_index
<oops.host.Host.from_index>` do, and the subfields that name an observation's files. This
chapter describes how to write a host. The support methods it describes begin with an
underscore, because they are not meant for callers, and their docstrings appear only in
the private copy of the API reference, so this chapter describes each of them in full.

The package of a host
---------------------

Hosts are not part of ``oops``. Each mission's hosts are a separate package, named
``rms-host-<mission>``, whose import name is ``host_<mission>``, and which depends on
``oops``. The package holds one module for each instrument in its ``oops`` subpackage,
such as ``host_cassini/oops/iss.py``, and each module defines one host: a subclass of
:class:`~oops.host.Host` that sets :attr:`~oops.host.Host.NAME`, the name used in
messages, such as "Cassini ISS", and calls its class method ``_register()`` on the line
after the class is defined:

.. code-block:: python

    import oops

    class MyCamera(oops.Host):

        NAME = 'My Mission Camera'
        ...

    MyCamera._register()

``_register()`` adds the class to the list of hosts that :meth:`Host.from_file
<oops.host.Host.from_file>` and :meth:`Host.from_index <oops.host.Host.from_index>`
consider, once, however often the module is imported. The class must define its own
``from_file``, and its own ``from_index`` if it overrides ``_detect_in_index``; otherwise
``_register()`` raises :class:`TypeError`, because the calls of the
:class:`~oops.host.Host` versions would return to the class and never end. The
``__init__.py`` of the ``oops`` subpackage imports every host module, so that importing
the subpackage registers all of the package's hosts. The ``__init__.py`` at the top of the
package gives the name of each host class without importing ``oops``, and imports the
``oops`` subpackage when one of those names is first used, through a module
``__getattr__``. A program that uses only the package's other tools then never loads
``oops``. The ``rms-host-cassini`` package is a complete example.

Recognizing a file
------------------

A host overrides the detectors that recognize its files. Each is a static method that
returns True for a file of this host, and the default returns False:

``_detect_in_pds3(label)``
    Given a parsed PDS3 label.
``_detect_in_vicar(label)``
    Given a parsed VICAR label.
``_detect_in_fits(hdulist)``
    Given an opened FITS file.
``_detect_in_file(filepath)``
    Given the path of a file in another format.
``_detect_in_index(label)``
    Given the parsed label of a PDS3 index. It returns None if the label cannot tell, in
    which case ``_detect_in_row`` is asked about the first row.
``_detect_in_row(row_dict)``
    Given the first row of an index, as a dictionary of column values. The row is the
    index row as the index table gives it, before any supplement is read or paired with
    it, so a host cannot detect its index by a column that only the supplement has.

A detector must recognize the files of its own instrument and no others. Two hosts that
both claim a file or an index make the read fail, with a message that lists them both.

Every registered host is asked about every file and every index, so a detector sees the
labels, headers, files, and rows of every mission. It must return True or False for any
of them, or None from ``_detect_in_index``, and it must never raise an exception. A
label can give a set, a list, or a number where a detector expects a string, so a
detector tests the type of a value before it calls a string method on it:

.. code-block:: python

    class MyCamera(Host):

        @staticmethod
        def _detect_in_pds3(label):
            # Every registered host sees every label, and another mission's label may
            # give a set of names
            host = label.get('INSTRUMENT_HOST_NAME', '')
            return isinstance(host, str) and host.startswith('MY MISSION')

An exception that a detector raises stops the file from being read, whichever host the
file belongs to. It is raised again as a :class:`~oops.host.HostError` whose message
gives the host whose detector failed and the file, with the detector's exception chained
to it.

Reading a file
--------------

A host's ``from_file`` reads its file through ``_read_fileinfo``, builds the constructor
arguments of its observation, applies the caller's overrides to them with
``_apply_overrides``, builds the observation, and sets the subfields for its files with
``_set_path_attributes``. It accepts every argument of :meth:`Host.from_file
<oops.host.Host.from_file>`, because the dispatcher passes them all, and may accept more
of its own.

``_read_fileinfo(fileinfo, *, formats, astrometry=False, pds3_options=None)``
    A class method that reads and parses a file for this host and returns its parsed
    content: a :class:`~pdsparser.Pds3Label` for a PDS3 label, a
    :class:`~vicar.VicarLabel` (with ``astrometry=True``) or :class:`~vicar.VicarImage`
    for a VICAR file, an :class:`~astropy.io.fits.HDUList` for a FITS file, or the path
    itself for a file in another format. ``formats`` lists the formats to consider, as
    letters: "P" for PDS3, "V" for VICAR, "F" for FITS, and "O" for other. Content that is
    already parsed is returned as it is, which is how the dispatcher hands over a VICAR
    file that it read to identify the host. A file that this host does not recognize
    raises :class:`~oops.host.WrongHostError`. A PDS3 label is parsed with
    ``pds3_options`` after this host's correction of label text, as described under
    `Correcting label text`_.

``_apply_overrides(params, *, timeshift=None, navigation=None, ..., **kwargs)``
    A static method that applies the standard overrides of ``from_file`` and
    ``from_index`` to the dictionary of the observation's constructor arguments, which
    it changes in place and returns. ``target``, ``lightsource``, ``path``, ``frame``,
    ``cadence``, ``fov``, and ``calibrations`` replace the host's values when they are
    not None, and a ``frame`` override, such as a :class:`~oops.frame.Cmatrix`, is used
    as it is given. ``timeshift``, ``tracker``, ``parallel``, and ``navigation`` wrap the
    cadence, path, and frame as the docstring of :meth:`~oops.host.Host.from_file`
    describes. ``tracker`` needs a target, from the dictionary or from the ``target``
    override, and raises :class:`~oops.OopsValueError` without one. Any other keyword in
    ``kwargs`` is left unused by this method; a host takes the keywords of its own as
    explicit keyword arguments of its ``from_file`` and ``from_index``, so that it
    raises :class:`TypeError` for any keyword it does not take. The subfields that name
    the files are not set here.

The subfields that name the files
---------------------------------

A host calls ``_set_path_attributes(obs, image_path, label_path)``, a static method, for
each observation it builds, after it has read its files and, for a file with an image
array, after it has inserted the ``data`` subfield. It sets the subfields that the
User's Guide describes under :ref:`the files of an observation
<user_guide_hosts_files>`.

The type of ``image_path`` tells the two cases apart. A ``str`` always means the relative
path of a file as a row of an index gives it. It is never converted to an FCPath, which
would make a relative path absolute by joining it to the current working directory,
where the file is not. The path of a file that the host read is always passed as an
FCPath or a ``pathlib.Path``, never as a ``str``, even when the caller gave it as a
``str``.

For an observation from a file, ``image_path`` is the path of the image file, as an
FCPath or a ``pathlib.Path``, whichever file the caller passed, and ``label_path`` is
the path of the detached PDS3 label if the host read it, and None otherwise.
``image_abspath`` is set when the host read the image file: when ``label_path`` is None,
because the host then read the image file itself; when the observation has a
``header_dict`` subfield, which is present exactly when the host read the label of the
image file itself, and reading the header alone counts as reading the file; and when the
observation has a ``data`` subfield, because the host then read its array.

For an observation from a row of an index, ``image_path`` is the relative path of the
file as the index gives it, such as the volume and the file specification name joined
with "/", given as a ``str``, and ``label_path`` is None. Only ``filepath``, that string
unchanged, and ``basename``, its last component, are set. The other subfields are not
set, because the index does not say where the volumes are.

Correcting label text
---------------------

Some product labels hold text that the PDS3 parser cannot read, such as a line of plain
prose outside any comment. The oops readers leave such corrections to the host of the
data set, which overrides the class method ``_correct_label_text(text, filepath)``. It
receives the text of the label, up to its END statement for an attached label, with
<LF> line terminators, and the path of its file, and returns the corrected text. The
default returns the text unchanged, and a host that keeps it has its labels parsed from
their files. The override must be a class method, as in the example below, and not a
static method as the detectors are: ``_register()`` raises :class:`TypeError` for a host
that defines it in any other way.

``_read_fileinfo`` calls the method whenever it parses a detached or attached PDS3 label
for its host, before the parser runs. The corrected text is parsed in place of the
file's, and the parsed label keeps the path of its file, so that its pointers find the
files beside it. The labels of an index and of its supplement are parsed as they are
written, without any correction.

The method also sees the labels of other hosts: when :meth:`Host.from_file
<oops.host.Host.from_file>` cannot parse a label as written, it tries the correction of
every registered host that has one. A correction must therefore change only the text
that has the defect it corrects and return any other text as it is, and it must never
raise an exception for the label of any mission. An exception that a correction raises
for a label offered this way stops the file from being read, whichever host the file
belongs to. It is raised again as a :class:`~oops.host.HostError` whose message gives
the host whose correction failed and the file, with the correction's exception chained
to it.

.. code-block:: python

    class MyCamera(Host):

        @classmethod
        def _correct_label_text(cls, text, filepath):
            return text.replace('\nExtended header missing.\n', '\n')

Reading the rows of an index
----------------------------

A host's ``from_index`` accepts every argument of :meth:`Host.from_index
<oops.host.Host.from_index>`, reads its rows through the class method
``_index_rows(filepath, *, supplement=Host.SUPPLEMENT, require_supplement=True,
label=None, row_dicts=None, pds3_options=None, filter=None, validate=None)``, and builds
one observation per row as the iteration reaches it. ``_index_rows`` returns an iterator
over the rows. Each row is a dictionary of every column's value exactly as the table
gives it, declared null values included, together with the "_mask" entry of each column,
which is True where the value is null, could not be read as its column's type, or lies
outside the column's VALID_MINIMUM and VALID_MAXIMUM. Where the index and its supplement
both have a column, the row has the index's value and mask. Its arguments are those of
:meth:`Host.from_index <oops.host.Host.from_index>`, plus these:

``require_supplement``
    True if the supplement must exist. A missing supplement label then raises
    :class:`FileNotFoundError`, and an index whose name gives no supplement name raises
    :class:`~oops.host.HostIndexError`. False reads the index alone in either case. A
    host whose supplement is optional, but that must refuse a missing file the caller
    named, passes ``require_supplement=supplement is not Host.SUPPLEMENT``. A host whose
    observations need the supplement's columns raises :class:`~oops.host.HostIndexError`
    itself for ``supplement=None``.

``validate``
    The check of each pair of rows. A column name, or a list or tuple of names, gives
    columns whose values the two rows must share. Two strings are the same if either
    one, in upper case, contains the other, so an empty string is the same as any
    string, and "C1" is the same as "C12". Two arrays, as in a column with more than one
    item, are the same if they have the same shape and the same values, compared
    exactly, so that the strings in two arrays must match in case and length. NaN is the
    same as NaN, alone or in an array. An empty list or tuple skips the comparison of
    columns. A function of the index row and the supplement row returns True if they
    match. By default, the columns that the two tables share are compared, except those
    of the file keys, and two tables that share no column raise
    :class:`~oops.host.HostIndexError`.

The call reads the index label, unless ``label`` is given, checks that the index belongs
to this host, and reads the supplement's label, parsed with the method of
``pds3_options`` alone. With ``row_dicts``, the tables are not read, and the iterator
yields each of the given rows that passes ``filter``.

How the rows of the index and of its supplement are paired is fixed for each host by
three class attributes:

:attr:`~oops.host.Host.MERGE_SUPPLEMENT_BY_FILE`
    False, the default, pairs each index row with the supplement row in the same
    position, reading the supplement in step with the index. True pairs each index row
    with the supplement row that gives the same file, wherever it is. The supplement is
    then read ahead only as far as that row, and a supplement row read early is held
    until its index row is reached, so a supplement whose rows are k places out of order
    holds at most k rows.

:attr:`~oops.host.Host.INDEX_FILE_KEY`
    The names of the columns whose values, joined with "/", give the file of an index
    row. The default is ("VOLUME_ID", "FILE_SPECIFICATION_NAME"), so that a cumulative
    index that lists one file name under two volumes is paired correctly. A host whose
    index gives the file in other columns lists them, for example
    ``("VOLUME_ID", "PATH_NAME", "FILE_NAME")``.

:attr:`~oops.host.Host.SUPPLEMENT_FILE_KEY`
    The names of the columns that give the file of a supplement row, with the same
    default and the same rules.

The files of two rows are compared without regard to case, to a leading "/" or "./", or
to the extension of the file name, so that a row that gives a product's label matches a
row that gives its data file.

A host whose supplement is not named after its index overrides the class method
``_supplement_path(index_path)``, which returns the path of the supplement beside the
index, or None if the index's name gives none. In this example, ``_from_row`` stands for
the host's own function that builds the observation of one row:

.. code-block:: python

    class MyCamera(Host):

        MERGE_SUPPLEMENT_BY_FILE = True
        INDEX_FILE_KEY = ('VOLUME_ID', 'PATH_NAME', 'FILE_NAME')

        @classmethod
        def _supplement_path(cls, index_path):
            return index_path.with_name(index_path.name.replace('_raw_image_index',
                                                                '_supplemental_index'))

        @classmethod
        def from_index(cls, filepath, *, supplement=Host.SUPPLEMENT, label=None,
                       row_dicts=None, pds3_options=None, filter=None, **overrides):
            rows = cls._index_rows(filepath, supplement=supplement, label=label,
                                   row_dicts=row_dicts, pds3_options=pds3_options,
                                   filter=filter)
            return (cls._from_row(row, **overrides) for row in rows)

The call to ``_index_rows`` raises :class:`~oops.host.WrongHostError` for an index of
another host, :class:`~oops.host.PdsHostError` for a label that cannot be parsed,
:class:`~oops.OopsValueError` for an invalid parser option or a label value that the
parser cannot convert, and :class:`FileNotFoundError` for a missing label. It raises
:class:`~oops.host.HostIndexError` for a label that does not describe a readable table,
for a required supplement whose name the index's name does not give, and for tables that
share no column when ``validate`` is not given. The iteration raises the errors that the
User's Guide lists under :ref:`reading an index <user_guide_hosts_index>`, each at the
row concerned. When the supplement is paired with the index, the first row of a table
that lacks a column that a file key lists raises :class:`~oops.host.HostIndexError`, whose
message gives the column and the table, with its path, as the index or the supplement.

Null values and other tools
---------------------------

:func:`~oops.host.is_pds3_null` tells whether a value from a PDS3 label or a VICAR header
is one of the texts in :data:`~oops.host.PDS3_NULL_TEXTS`, which stand for a missing
value. Every host leaves out an item whose value is one of them, so that all hosts leave
out the same items. Numeric fill values, such as -999, differ from one data set to
another, and each host treats them as its data sets require and documents what it does.

The subpackage also provides :func:`~oops.host.read_pds3_image_array` and
:func:`~oops.host.get_fits_image_hdu`, which read image arrays, and the
:class:`~oops.host.HostError` exceptions that a host raises for a file it cannot read:
:class:`~oops.host.HostFormatError` and its subclasses :class:`~oops.host.PdsHostError`
and :class:`~oops.host.VicarHostError` for a file with invalid syntax,
:class:`~oops.host.HostIndexError` for an index that cannot be read, and
:class:`~oops.host.WrongHostError` for a file of another host.
