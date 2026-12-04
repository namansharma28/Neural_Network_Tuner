import copy
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


class QuantizationError(ValueError):
    """Raised when quantization is unsupported or fails for the target model."""


class _QuantizedWrapper(nn.Module):
    """Wrap an eager nn.Module with QuantStub and DeQuantStub for static PTQ."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.quant = torch.ao.quantization.QuantStub()
        self.inner = inner
        self.dequant = torch.ao.quantization.DeQuantStub()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.quant(x)
        x = self.inner(x)
        return self.dequant(x)


def _select_qengine() -> str:
    supported = torch.backends.quantized.supported_engines
    for candidate in ("x86", "fbgemm", "qnnpack"):
        if candidate in supported:
            return candidate
    if supported:
        return supported[0]
    raise QuantizationError("No PyTorch quantized backend engine is available on this system.")


def apply_quantization(
    module: nn.Module,
    *,
    mode: str = "dynamic_int8",
    input_shape: tuple[int, ...] | list[int] | None = None,
    calibration_batches: int = 4,
    save_path: Path | None = None,
) -> dict[str, Any]:
    """
    Apply PyTorch INT8 quantization (dynamic or static PTQ) on CPU.
    """
    if isinstance(module, torch.jit.ScriptModule):
        raise QuantizationError(
            "TorchScript archives cannot be quantized directly via eager-mode PyTorch quantization. "
            "Upload a state_dict paired with a supported architecture."
        )

    engine = _select_qengine()
    torch.backends.quantized.engine = engine

    source_model = copy.deepcopy(module).cpu().eval()

    if mode == "dynamic_int8":
        has_dynamic_layers = any(
            isinstance(m, (nn.Linear, nn.LSTM, nn.GRU)) for m in source_model.modules()
        )
        if not has_dynamic_layers:
            raise QuantizationError(
                "Dynamic INT8 quantization requires at least one Linear, LSTM, or GRU layer."
            )

        quantized_model = torch.ao.quantization.quantize_dynamic(
            source_model,
            {nn.Linear, nn.LSTM, nn.GRU},
            dtype=torch.qint8,
        )
        note = (
            "Applied PyTorch dynamic INT8 quantization to Linear/RNN layers. "
            "Conv2d layers remain FP32 in dynamic mode."
        )

    elif mode == "static_int8":
        if not input_shape or len(input_shape) < 2:
            raise QuantizationError("Static INT8 quantization requires a valid input_shape for calibration.")

        wrapped = _QuantizedWrapper(source_model)
        wrapped.eval()
        wrapped.qconfig = torch.ao.quantization.get_default_qconfig(engine)
        prepared = torch.ao.quantization.prepare(wrapped, inplace=False)

        with torch.no_grad():
            for _ in range(max(1, calibration_batches)):
                _ = prepared(torch.randn(*input_shape))

        quantized_model = torch.ao.quantization.convert(prepared, inplace=False)
        # Verify forward pass actually works on quantized ops
        try:
            with torch.no_grad():
                _ = quantized_model(torch.randn(*input_shape))
        except Exception as exc:
            raise QuantizationError(
                f"Static INT8 quantized forward pass is not supported for this architecture ({exc}). "
                "Try Dynamic INT8 quantization instead."
            ) from exc

        note = (
            f"Applied static INT8 PTQ with {calibration_batches} calibration batches "
            f"using the '{engine}' quantized backend."
        )
    else:
        raise QuantizationError(f"Unsupported quantization mode '{mode}'.")

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            torch.jit.script(quantized_model).save(str(save_path))
        except Exception:
            torch.save(quantized_model.state_dict(), save_path)

    return {
        "model": quantized_model,
        "technique": "quantization",
        "mode": mode,
        "backend_engine": engine,
        "original_precision": "fp32",
        "optimized_precision": "int8",
        "note": note,
    }
