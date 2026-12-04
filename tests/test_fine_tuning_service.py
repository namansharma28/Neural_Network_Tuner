from pathlib import Path
import sys

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.fine_tuning import fine_tune_model
from app.services.model_loader import SimpleMLP


def test_fine_tuning_on_synthetic_demo_dataset(tmp_path: Path) -> None:
    model = SimpleMLP(num_classes=10)
    save_path = tmp_path / "finetuned.pth"
    progress_calls: list[int] = []

    result = fine_tune_model(
        model,
        input_shape=(1, 1, 28, 28),
        dataset_source="synthetic_demo",
        epochs=2,
        learning_rate=1e-3,
        batch_size=16,
        optimizer_name="adam",
        save_path=save_path,
        progress_callback=lambda ep, _tot, _m: progress_calls.append(ep),
    )

    assert save_path.exists()
    assert len(result["history"]) == 2
    assert progress_calls == [1, 2]
    assert result["final_val_acc"] >= 0.0
    assert result["final_train_loss"] >= 0.0
