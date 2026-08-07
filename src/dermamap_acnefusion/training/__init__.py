"""Clean-room source-aware training foundations."""

from dermamap_acnefusion.training.batching import (
    PreparedTrainingSample,
    prepare_training_input,
    prepare_training_sample,
    source_point_to_candidate_site,
)
from dermamap_acnefusion.training.config import (
    TRAINING_TASKS,
    DatasetSourceConfig,
    LoadedTrainingRunConfig,
    LossWeights,
    TrainingConfigError,
    TrainingModelConfig,
    TrainingRunConfig,
    load_training_run_config,
)
from dermamap_acnefusion.training.fixture import (
    SoftwareFixtureError,
    write_software_fixture,
)
from dermamap_acnefusion.training.losses import (
    masked_binary_cross_entropy_with_logits,
    masked_cross_entropy,
    masked_smooth_l1,
)
from dermamap_acnefusion.training.supervision import (
    CategoricalObservation,
    CategoricalTargets,
    DenseBinaryObservation,
    DenseBinaryTargets,
    SupervisionContractError,
    SupervisionScope,
    build_categorical_targets,
    build_dense_binary_targets,
    gather_task_availability,
)
from dermamap_acnefusion.training.trainer import (
    TrainingExecutionError,
    TrainingRunResult,
    load_training_catalog,
    run_training,
)

__all__ = [
    "TRAINING_TASKS",
    "CategoricalObservation",
    "CategoricalTargets",
    "DatasetSourceConfig",
    "DenseBinaryObservation",
    "DenseBinaryTargets",
    "LoadedTrainingRunConfig",
    "LossWeights",
    "PreparedTrainingSample",
    "SoftwareFixtureError",
    "SupervisionContractError",
    "SupervisionScope",
    "TrainingConfigError",
    "TrainingExecutionError",
    "TrainingModelConfig",
    "TrainingRunConfig",
    "TrainingRunResult",
    "build_categorical_targets",
    "build_dense_binary_targets",
    "gather_task_availability",
    "load_training_catalog",
    "load_training_run_config",
    "masked_binary_cross_entropy_with_logits",
    "masked_cross_entropy",
    "masked_smooth_l1",
    "prepare_training_input",
    "prepare_training_sample",
    "run_training",
    "source_point_to_candidate_site",
    "write_software_fixture",
]
