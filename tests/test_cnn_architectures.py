from opensoundscape.ml import cnn_architectures
import pytest
import torch

# test_cnn.py tests that all registered architectures are able to
# predict on a sample (with modified input channels and output size)


def test_freeze_feature_extractor():
    """should disable grad on feature extractor but not classifier"""
    arch = cnn_architectures.resnet18(2, freeze_feature_extractor=True, weights=None)
    assert not arch.parameters().__next__().requires_grad
    assert arch.fc.parameters().__next__().requires_grad


def test_modify_out_shape():
    """test modifying number of output nodes (classes)"""
    arch = cnn_architectures.resnet18(10, weights=None)
    assert arch.fc.out_features == 10


def test_freeze_params():
    """tests that model parameters are frozen"""
    arch = cnn_architectures.resnet18(100, weights=None)
    cnn_architectures.freeze_params(arch)
    for param in arch.parameters():
        assert param.requires_grad == False


def test_resnet18():
    arch = cnn_architectures.resnet18(num_classes=2, weights=None)
    assert isinstance(arch, torch.nn.Module)


def test_resnet34():
    arch = cnn_architectures.resnet34(10, weights=None)
    assert isinstance(arch, torch.nn.Module)


def test_resnet50():
    arch = cnn_architectures.resnet50(2000, weights=None)
    assert isinstance(arch, torch.nn.Module)


def test_resnet101():
    arch = cnn_architectures.resnet101(4, weights=None)
    assert isinstance(arch, torch.nn.Module)


def test_resnet152():
    arch = cnn_architectures.resnet152(3, weights=None)
    assert isinstance(arch, torch.nn.Module)


def test_alexnet():
    arch = cnn_architectures.alexnet(2, weights=None)
    assert isinstance(arch, torch.nn.Module)


def test_vgg11_bn():
    arch = cnn_architectures.vgg11_bn(2, weights=None)
    assert isinstance(arch, torch.nn.Module)


def test_squeezenet1_0():
    arch = cnn_architectures.squeezenet1_0(10, weights=None)
    assert isinstance(arch, torch.nn.Module)


def test_densenet121():
    arch = cnn_architectures.densenet121(111, weights=None)
    assert isinstance(arch, torch.nn.Module)


def test_use_no_weights():
    arch = cnn_architectures.resnet50(2000, weights=None)
    assert isinstance(arch, torch.nn.Module)


@pytest.fixture()
def fake_weight_download(monkeypatch):
    """replace torchvision's download of pretrained weights with a local state dict

    returns the list of urls that were requested
    """
    import torchvision
    import torchvision.models._api as tv_api

    state_dict = torchvision.models.resnet18(weights=None).state_dict()
    requested_urls = []

    def fake_download(url, *args, **kwargs):
        requested_urls.append(url)
        return state_dict

    monkeypatch.setattr(tv_api, "load_state_dict_from_url", fake_download)
    return requested_urls


def test_load_default_weights(fake_weight_download):
    """weights='DEFAULT' loads the pretrained torchvision weights (download mocked)"""
    arch = cnn_architectures.resnet18(4, weights="DEFAULT")
    assert isinstance(arch, torch.nn.Module)
    assert arch.fc.out_features == 4
    assert len(fake_weight_download) == 1


def test_load_specific_weights(fake_weight_download):
    """weights name is forwarded to torchvision (download mocked)"""
    arch = cnn_architectures.resnet18(4, weights="IMAGENET1K_V1")
    assert isinstance(arch, torch.nn.Module)
    assert len(fake_weight_download) == 1
    assert "resnet18" in fake_weight_download[0]


@pytest.mark.network
def test_load_default_weights_real_download():
    """the one test that really downloads pretrained weights (cached by torch after first run)"""
    arch = cnn_architectures.resnet18(4, weights="DEFAULT")
    assert isinstance(arch, torch.nn.Module)
    assert arch.fc.out_features == 4


def test_efficientnet_noweights():
    arch = cnn_architectures.efficientnet_b0(2, weights=None)
    assert isinstance(arch, torch.nn.Module)


def test_efficientnet_b0():
    arch = cnn_architectures.efficientnet_b0(2, weights=None)
    assert isinstance(arch, torch.nn.Module)


def test_efficientnet_b4():
    arch = cnn_architectures.efficientnet_b4(2, weights=None)
    assert isinstance(arch, torch.nn.Module)


def test_noninteger_output_nodes():
    with pytest.raises(TypeError):
        arch = cnn_architectures.resnet101(4.5, weights=None)
