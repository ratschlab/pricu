API reference
=============

All names are importable from ``pricu``.

Data sources
------------

.. autofunction:: pricu.download_src
.. autofunction:: pricu.import_src
.. autofunction:: pricu.import_table
.. autofunction:: pricu.attach_src
.. autofunction:: pricu.detach_src
.. autofunction:: pricu.get_src
.. autofunction:: pricu.attached_srcs
.. autofunction:: pricu.list_src_versions
.. autofunction:: pricu.check_src_fingerprint
.. autofunction:: pricu.mark_src_dir
.. autoclass:: pricu.SourceEnv
.. autoclass:: pricu.SourceTable
.. autoexception:: pricu.DownloadError
.. autoexception:: pricu.DownloadWarning
.. autoclass:: pricu.SourceCheck
.. autoexception:: pricu.SourceVersionError
.. autoexception:: pricu.SourceVersionWarning

Concepts
--------

.. autofunction:: pricu.load_concept
.. autofunction:: pricu.load_concepts
.. autofunction:: pricu.load_concept_dict
.. autofunction:: pricu.load_concept_cfg

Cohorts and grids
-----------------

.. autofunction:: pricu.extract_ts
.. autofunction:: pricu.stay_windows
.. autofunction:: pricu.clip_max_len
.. autofunction:: pricu.clip_to_windows
.. autofunction:: pricu.expand_to_grid

Tables
------

.. autoclass:: pricu.IdTable
.. autoclass:: pricu.TsTable
.. autoclass:: pricu.WinTable
.. autoclass:: pricu.BinMode

MEDS export
-----------

.. autofunction:: pricu.export_meds
.. autofunction:: pricu.validate_meds
.. autoclass:: pricu.MedsExportReport
.. autoclass:: pricu.MedsValidationReport

Exclusions
----------

.. autofunction:: pricu.apply_exclusions
.. autoclass:: pricu.Exclusion
.. autofunction:: pricu.count_obs_per_stay
.. autofunction:: pricu.max_gap_per_stay

Logging
-------

.. autofunction:: pricu.setup_logging

Command line
------------

.. pricu-generated: cli
