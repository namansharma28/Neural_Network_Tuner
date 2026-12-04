from pydantic import BaseModel


class ArchitectureInfo(BaseModel):
    key: str
    label: str
    input_shape: list[int]


class LayerInfo(BaseModel):
    name: str
    layer_type: str
    num_params: int
    trainable_params: int
    weight_shapes: dict[str, list[int]]


class ParameterDistributionItem(BaseModel):
    layer_type: str
    params: int
    percentage: float


class ModelAnalysisResponse(BaseModel):
    model_name: str
    architecture: str
    load_mode: str
    total_parameters: int
    trainable_parameters: int
    non_trainable_parameters: int
    num_layers: int
    layers: list[LayerInfo]
    parameter_distribution: list[ParameterDistributionItem]
    disk_size_bytes: int
    disk_size_mb: float
    param_memory_bytes: int
    param_memory_mb: float
    supported_input_dimensions: list[int] | None = None
    notes: str | None = None


class ModelSummary(BaseModel):
    id: int
    name: str
    filename: str
    file_size_bytes: int
    framework: str
    architecture: str | None = None
    total_params: int | None = None
    trainable_params: int | None = None
    non_trainable_params: int | None = None
    num_layers: int | None = None
    status: str
    created_at: str


class ModelDetailResponse(ModelSummary):
    analysis: ModelAnalysisResponse | None = None


class AnalyzeRequest(BaseModel):
    architecture: str | None = None
