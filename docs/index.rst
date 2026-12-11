GEAK V5 documentation
=====================

.. image:: ../examples/images/logo.png
   :alt: GEAK V5
   :width: 304px
   :align: center

GEAK V5 helps an agent improve a serving workload on AMD GPUs. Its Brain chooses
an experiment, assigns a module and uses the module's evidence to decide the
next step. Independent tasks can run in parallel. The objective and acceptance
criteria stay with the workload.

.. image:: ../examples/images/dynamic-loop.png
   :alt: Brain issues a plan to a module and uses its report to plan the next experiment.

Start with :doc:`install/install` and :doc:`how-to/run-agent`. See
:doc:`conceptual/geak-pipeline` for the roles of Brain, the modules and GEAK Omni.

The `V5 preview source <https://github.com/AMD-AGI/GEAK/tree/geak-x-preview>`_
includes the skills, runner adapters and CPU checks.

.. toctree::
   :maxdepth: 2

   install/install
   conceptual/geak-pipeline
   how-to/run-agent
   license
