"""Hub search across all publishers, with an mlx-community checkbox (MLX-145)."""

import pytest
from django.contrib.auth import get_user_model
from django.urls import reverse

from orchestrator.downloader import start_model_download
from orchestrator.models import ModelDownload
from orchestrator.security_utils import build_models_redirect_url
from orchestrator.ui_selectors import fetch_hf_models, mlx_models_first

pytestmark = [pytest.mark.django_db, pytest.mark.ticket("MLX-145")]


@pytest.fixture
def hf_get(mocker):
    mock_get = mocker.patch("orchestrator.ui_selectors.huggingface_get")
    mock_get.return_value.json.return_value = [
        {"id": "precisit/Demo-MLX-4bit", "tags": ["mlx"]},
        {"id": "mistralai/Demo", "tags": ["vllm"], "library_name": "vllm"},
    ]
    return mock_get


@pytest.fixture
def logged_client(client):
    client.force_login(get_user_model().objects.create_user("operator"))
    return client


def _params(mock_get) -> dict:
    return mock_get.call_args.kwargs["params"]


@pytest.mark.ac("MLX-145:AC1")
def test_text_search_covers_all_publishers_and_formats(hf_get) -> None:
    models = fetch_hf_models("demo")

    scopes = [
        {k: v for k, v in call.kwargs["params"].items() if k in ("author", "filter", "search")}
        for call in hf_get.call_args_list
    ]
    assert scopes == [{"filter": "mlx", "search": "demo"}, {"search": "demo"}]
    assert [(m["author"], m["is_mlx"]) for m in models] == [
        ("precisit", True),
        ("mistralai", False),
    ]


@pytest.mark.ac("MLX-145:AC1")
def test_mlx_repos_come_first_and_keep_their_order() -> None:
    models = [{"name": n, "is_mlx": mlx} for n, mlx in (("a", False), ("b", True), ("c", True))]

    assert [m["name"] for m in mlx_models_first(models)] == ["b", "c", "a"]


@pytest.mark.ac("MLX-145:AC2")
def test_checkbox_limits_search_to_mlx_community(hf_get) -> None:
    fetch_hf_models("demo", mlx_community=True)

    assert _params(hf_get)["author"] == "mlx-community"


@pytest.mark.ac("MLX-145:AC3")
def test_browsing_without_text_lists_mlx_repos_of_all_publishers(hf_get) -> None:
    fetch_hf_models()

    assert "author" not in _params(hf_get)
    assert _params(hf_get)["filter"] == "mlx"


@pytest.mark.ac("MLX-145:AC4")
def test_hub_page_shows_unchecked_box_and_flags_non_mlx_repo(hf_get, logged_client) -> None:
    html = logged_client.get(reverse("models"), {"tab": "hub", "q": "demo"}).content.decode()

    assert "mlx-community only" in html
    assert 'name="mlx_community" value="1" checked' not in html
    assert html.count("Not tagged MLX") == 1
    assert "author" not in _params(hf_get)


@pytest.mark.ac("MLX-145:AC2")
def test_hub_page_keeps_checkbox_in_links_and_download_forms(hf_get, logged_client) -> None:
    html = logged_client.get(
        reverse("models"), {"tab": "hub", "q": "demo", "mlx_community": "1"}
    ).content.decode()

    assert _params(hf_get)["author"] == "mlx-community"
    assert 'name="mlx_community" value="1" checked' in html
    assert "&mlx_community=1" in html
    assert '<input type="hidden" name="mlx_community" value="1">' in html


@pytest.mark.ac("MLX-145:AC2")
def test_download_redirect_keeps_checkbox(mocker, logged_client) -> None:
    mocker.patch("orchestrator.views.start_model_download")
    response = logged_client.post(
        reverse("download"),
        {"repo_id": "precisit/Demo", "tab": "hub", "mlx_community": "1", "fits_mac": "1"},
    )

    assert "mlx_community=1" in response.url
    assert "fits_mac=1" in response.url


@pytest.mark.ac("MLX-145:AC2")
def test_redirect_drops_invalid_checkbox_value() -> None:
    assert "mlx_community" not in build_models_redirect_url({"tab": "hub", "mlx_community": "x"})


@pytest.mark.ac("MLX-145:AC5")
def test_download_refuses_folder_holding_another_publishers_model(tmp_path, settings, mocker) -> None:
    settings.MODELS_DIR = str(tmp_path)
    thread = mocker.patch("orchestrator.downloader.threading.Thread")
    first = start_model_download("mlx-community/Demo-4bit")
    (tmp_path / "Demo-4bit").mkdir()
    thread.reset_mock()

    with pytest.raises(ValueError, match="already holds mlx-community/Demo-4bit"):
        start_model_download("someone/Demo-4bit")

    thread.assert_not_called()
    assert list(ModelDownload.objects.all()) == [first]


@pytest.mark.ac("MLX-145:AC5")
def test_download_same_repo_can_be_retried(tmp_path, settings, mocker) -> None:
    settings.MODELS_DIR = str(tmp_path)
    thread = mocker.patch("orchestrator.downloader.threading.Thread")
    record = start_model_download("mlx-community/Demo-4bit")
    ModelDownload.objects.filter(pk=record.pk).update(status="FAILED")
    (tmp_path / "Demo-4bit").mkdir()

    start_model_download("mlx-community/Demo-4bit")

    assert thread.call_count == 2
