import pytest
import torch
from conftest import TEST_IMAGE_SIZE, TEST_MODEL

import export_onnx
from models.classifier import MelanomaClassifier

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    torch.manual_seed(0)
    model = MelanomaClassifier(TEST_MODEL, pretrained=False).eval()
    path = tmp_path_factory.mktemp("onnx") / "model.onnx"
    export_onnx.export_onnx(model, path, TEST_IMAGE_SIZE, metadata={"model_name": TEST_MODEL})
    return model, path


def test_onnx_runtime_matches_pytorch_on_random_input(exported):
    model, path = exported
    diff = export_onnx.check_parity(model, path, TEST_IMAGE_SIZE, batch_sizes=(1, 3, 8))
    assert diff < 1e-4


def test_exported_graph_has_named_dynamic_batch_and_metadata(exported):
    _, path = exported
    proto = onnx.load(str(path))
    (inp,) = proto.graph.input
    assert inp.name == "image"
    dims = inp.type.tensor_type.shape.dim
    assert dims[0].dim_param  # symbolic batch dimension
    assert [d.dim_value for d in dims[1:]] == [3, TEST_IMAGE_SIZE, TEST_IMAGE_SIZE]
    assert {p.key: p.value for p in proto.metadata_props}["model_name"] == TEST_MODEL


def test_parity_check_catches_a_different_model(exported):
    _, path = exported
    torch.manual_seed(1)
    other = MelanomaClassifier(TEST_MODEL, pretrained=False).eval()
    with pytest.raises(export_onnx.ParityError):
        export_onnx.check_parity(other, path, TEST_IMAGE_SIZE)


def test_export_cli(tmp_path):
    checkpoint = tmp_path / "fold1_best.pth"
    torch.save(MelanomaClassifier(TEST_MODEL, pretrained=False).state_dict(), checkpoint)
    out = tmp_path / "fold1.onnx"
    args = ["--checkpoint", str(checkpoint), "--output", str(out),
            "--model", TEST_MODEL, "--image-size", str(TEST_IMAGE_SIZE)]
    assert export_onnx.main(args) == 0
    assert out.is_file()

    assert export_onnx.main(["--checkpoint", str(tmp_path / "missing.pth"), "--output", str(out)]) == 2
    wrong_arch = ["--checkpoint", str(checkpoint), "--output", str(out), "--model", "resnet34"]
    assert export_onnx.main(wrong_arch) == 2
