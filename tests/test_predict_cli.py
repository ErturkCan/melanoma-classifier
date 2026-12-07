import json

import pytest
import torch
from conftest import TEST_IMAGE_SIZE, TEST_MODEL, write_images

import predict
from models.classifier import MelanomaClassifier

BASE = ["--model", TEST_MODEL, "--image-size", str(TEST_IMAGE_SIZE), "--device", "cpu"]


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("ckpt") / "fold1_best.pth"
    torch.manual_seed(0)
    torch.save(MelanomaClassifier(TEST_MODEL, pretrained=False).state_dict(), path)
    return path


@pytest.fixture
def images(tmp_path):
    folder = tmp_path / "images"
    write_images(folder, n_per_class=2)
    return folder


def run_cli(capsys, *args):
    code = predict.main([*BASE, *args])
    out = capsys.readouterr().out
    return code, (json.loads(out) if out.strip() else None)


def test_single_image_json(capsys, checkpoint, images):
    image = next(images.glob("*.jpg"))
    code, report = run_cli(capsys, "--image", str(image), "--checkpoint", str(checkpoint))
    assert code == predict.EXIT_OK
    (result,) = report["results"]
    assert result["image"] == str(image)
    assert 0 <= result["probability"] <= 1
    assert result["prediction"] in {"melanoma", "benign"}
    assert report["tta"] is True and report["errors"] == []


def test_folder_batch_mode_without_tta_matches_order(capsys, checkpoint, images, tmp_path):
    (images / "notes.txt").write_text("not an image")
    out = tmp_path / "preds.json"
    code, _ = run_cli(capsys, "--folder", str(images), "--checkpoint", str(checkpoint),
                      "--no-tta", "--batch-size", "3", "--output", str(out))
    assert code == predict.EXIT_OK
    report = json.loads(out.read_text())
    assert report["summary"] == {"total": 4, "scored": 4, "failed": 0}
    assert [r["image"] for r in report["results"]] == sorted(str(p) for p in images.glob("*.jpg"))


def test_corrupt_image_is_reported_with_exit_4(capsys, checkpoint, images):
    (images / "broken.jpg").write_bytes(b"not a jpeg")
    code, report = run_cli(capsys, "--folder", str(images), "--checkpoint", str(checkpoint), "--no-tta")
    assert code == predict.EXIT_PARTIAL
    assert report["summary"] == {"total": 5, "scored": 4, "failed": 1}
    assert report["errors"][0]["image"].endswith("broken.jpg")


@pytest.mark.parametrize("make_args", [
    lambda d, c: ["--image", str(d / "missing.jpg"), "--checkpoint", str(c)],
    lambda d, c: ["--image", str(d), "--checkpoint", str(c)],
    lambda d, c: ["--folder", str(d / "missing"), "--checkpoint", str(c)],
    lambda d, c: ["--folder", str(d / "empty"), "--checkpoint", str(c)],
    lambda d, c: ["--image", str(d / "notes.txt"), "--checkpoint", str(c)],
    lambda d, c: ["--image", str(next(d.glob("*.jpg"))), "--checkpoint", str(d / "nope.pth")],
    lambda d, c: ["--image", str(next(d.glob("*.jpg"))), "--checkpoint", str(c), "--threshold", "2"],
])
def test_bad_input_exits_2(capsys, checkpoint, images, make_args):
    (images / "empty").mkdir()
    (images / "notes.txt").write_text("x")
    code, report = run_cli(capsys, *make_args(images, checkpoint))
    assert code == predict.EXIT_USAGE
    assert report is None


def test_unloadable_model_exits_3(capsys, checkpoint, images, tmp_path):
    image = str(next(images.glob("*.jpg")))
    garbage = tmp_path / "garbage.pth"
    garbage.write_bytes(b"\x00" * 64)
    assert run_cli(capsys, "--image", image, "--checkpoint", str(garbage))[0] == predict.EXIT_MODEL
    code = predict.main(["--image", image, "--checkpoint", str(checkpoint), "--model", "resnet34"])
    assert code == predict.EXIT_MODEL
    bad_onnx = tmp_path / "bad.onnx"
    bad_onnx.write_bytes(b"nope")
    assert run_cli(capsys, "--image", image, "--onnx", str(bad_onnx))[0] == predict.EXIT_MODEL


def test_missing_required_source_is_usage_error():
    with pytest.raises(SystemExit) as exc:
        predict.main(["--checkpoint", "x.pth"])
    assert exc.value.code == 2


def test_onnx_backend_matches_pytorch(capsys, checkpoint, images, tmp_path):
    pytest.importorskip("onnxruntime")
    import export_onnx

    onnx_path = tmp_path / "model.onnx"
    model = MelanomaClassifier(TEST_MODEL, pretrained=False)
    model.load_state_dict(torch.load(checkpoint, weights_only=True))
    export_onnx.export_onnx(model.eval(), onnx_path, TEST_IMAGE_SIZE, metadata={"model_name": TEST_MODEL})

    _, torch_report = run_cli(capsys, "--folder", str(images), "--checkpoint", str(checkpoint))
    code, onnx_report = run_cli(capsys, "--folder", str(images), "--onnx", str(onnx_path))
    assert code == predict.EXIT_OK
    assert onnx_report["model"]["backend"] == "onnxruntime"
    for a, b in zip(torch_report["results"], onnx_report["results"], strict=True):
        assert a["probability"] == pytest.approx(b["probability"], abs=1e-4)
