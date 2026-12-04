``oops.host`` subpackage
========================

The ``oops.host`` subpackage defines :class:`~oops.host.Host`, the base class of the
hosts that read the data files of a mission instrument and return the
:class:`~oops.Observation` objects that describe them. :class:`~oops.host.Host` is also
available as ``oops.Host``. The hosts themselves are separate packages, one for each
mission. The :doc:`User's Guide </user_guide/user_guide_hosts>` describes how to install,
register, and use them, and the :doc:`Developer's Guide </dev_guide/dev_guide_hosts>`
describes how to write one.

.. automodule:: oops.host
    :member-order: bysource
    :members:
    :show-inheritance:
    :exclude-members: __dict__, __hash__, __module__, __weakref__, __annotations__
